"""AFNO -- Adaptive Fourier Neural Operator (1-D / 2-D / 3-D).

**Paper:** Guibas et al., *"Adaptive Fourier Neural Operators: Efficient
Token Mixers for Transformers"* (ICLR 2022).
https://arxiv.org/abs/2111.13587

A spectral token-mixing layer: ``rfft`` → block-diagonal complex channel
mixing in the Fourier domain → softshrink → ``irfft`` → residual add.
The module family below implements the operator in one, two and three
spatial dimensions (``AFNO1D`` / ``AFNO2D`` / ``AFNO3D``), channel-last.

* ``AFNO1D`` -- 1-D mixing; numerical forward parity with the upstream
  NVlabs ``AFNO1D`` reference (``afno/afno1d.py`` @ ``941e924``) under
  both the NVlabs-default (ReLU + ``sparsity_threshold=0.01``) and
  DPOT-style (exact GELU, no softshrink) configurations is verified by
  ``scripts/compare_afno.py``.

* ``AFNO2D`` -- standalone, generalized extract of the in-house Equinox
  ``AFNO2D`` used by the DPOT port (see ``foundax/dpot.py`` and
  ``repos/jax_dpot``), which was verified against the PyTorch DPOT
  reference at 1e-4.  Numerical forward parity with the upstream NVlabs
  ``AFNO2D`` reference is verified by ``scripts/compare_afno.py``.

* ``AFNO3D`` -- 3-D mixing; *experimental* (no upstream oracle exists:
  NVlabs ships only the 1-D / 2-D variants).  It is verified against an
  independently written naive PyTorch reference of the paper's equations
  (rfft3 → block-diagonal complex mixing → softshrink → irfft3 →
  residual) in ``scripts/compare_afno.py`` -- labelled
  '(experimental — no upstream oracle; naive-reference parity)'.

Generalizations over the in-house version (all default to the in-house /
DPOT behaviour):

* ``act`` -- pointwise activation of the first mixing stage.  Default is
  exact GELU (the DPOT convention); pass ``jax.nn.relu`` to match the
  NVlabs reference.
* ``sparsity_threshold`` -- softshrink threshold applied to the mixed
  spectrum before the inverse transform.  Default ``0.0`` (no softshrink,
  the DPOT convention); the NVlabs reference defaults to ``0.01``.
* ``modes`` -- number of Fourier modes retained per spatial axis
  (``None`` keeps every mode, the NVlabs ``hard_thresholding_fraction=1``
  behaviour; an int keeps the first ``min(modes, size)`` modes per axis,
  the DPOT convention).

.. warning::

    The upstream NVlabs repository
    (https://github.com/NVlabs/AFNO-transformer) is licensed under
    **CC BY-NC-SA 4.0** (non-commercial, share-alike).  It is used here
    as a *local numerical oracle only* (cloned into the gitignored
    ``og_repos/`` directory, pinned commit ``941e924``) and is never
    vendored or redistributed.  This foundax implementation is an
    independent re-implementation from the in-house Equinox port; no
    upstream source code is copied into the repository.

Usage::

    import jax
    import jax.numpy as jnp
    import foundax as fx
    from foundax.architectures.afno import AFNO2D, Block

    # Unbatched channel-last sample (foundax convention):
    model = fx.afno2d(width=32, num_blocks=4)
    x = jax.random.normal(jax.random.PRNGKey(0), (16, 16, 32))
    y = model(x)                    # (16, 16, 32)

    # Batched channel-last input is also accepted directly:
    y = model(x[None])              # (1, 16, 16, 32)

    # NVlabs-compatible configuration (ReLU + softshrink, all modes):
    nv = fx.afno2d(
        width=32, num_blocks=4,
        sparsity_threshold=0.01, act=jax.nn.relu, modes=None,
    )
"""

from __future__ import annotations

import functools
from typing import Callable, Optional

import equinox as eqx
import jax
import jax.numpy as jnp

from .common import irfftn_hermitian


# Match PyTorch nn.GELU() which uses exact GELU (approximate=False) —
# the activation of the in-house DPOT AFNO2D.
_gelu_exact = functools.partial(jax.nn.gelu, approximate=False)


def soft_shrink(x: jnp.ndarray, threshold: float) -> jnp.ndarray:
    """Softshrink ``sign(x) * max(|x| - threshold, 0)`` (PyTorch ``F.softshrink``)."""
    return jnp.where(
        x > threshold,
        x - threshold,
        jnp.where(x < -threshold, x + threshold, jnp.zeros_like(x)),
    )


def _block_diagonal_mix(
    xr: jnp.ndarray,
    xi: jnp.ndarray,
    w1: jnp.ndarray,
    b1: jnp.ndarray,
    w2: jnp.ndarray,
    b2: jnp.ndarray,
    act: Callable,
    sparsity_threshold: float,
):
    """Block-diagonal complex channel mixing shared by the 1-D / 2-D / 3-D AFNOs.

    Applies the two-stage real/imag mixing of the NVlabs AFNO reference
    (``o1 = act(W1 x + b1)``, ``o2 = W2 o1 + b2``) to the kept Fourier
    modes and returns the mixed real/imag parts, softshrunk when
    ``sparsity_threshold > 0``.  ``xr``/``xi`` are ``(..., num_blocks,
    block_size)`` channel-block views of the spectrum.
    """
    o1r = act(
        jnp.einsum("...bi,bio->...bo", xr, w1[0])
        - jnp.einsum("...bi,bio->...bo", xi, w1[1])
        + b1[0]
    )
    o1i = act(
        jnp.einsum("...bi,bio->...bo", xi, w1[0])
        + jnp.einsum("...bi,bio->...bo", xr, w1[1])
        + b1[1]
    )

    o2r = (
        jnp.einsum("...bi,bio->...bo", o1r, w2[0])
        - jnp.einsum("...bi,bio->...bo", o1i, w2[1])
        + b2[0]
    )
    o2i = (
        jnp.einsum("...bi,bio->...bo", o1i, w2[0])
        + jnp.einsum("...bi,bio->...bo", o1r, w2[1])
        + b2[1]
    )

    if sparsity_threshold > 0:
        o2r = soft_shrink(o2r, sparsity_threshold)
        o2i = soft_shrink(o2i, sparsity_threshold)
    return o2r, o2i


def _kept_modes(size: int, modes: Optional[int]) -> int:
    """Number of Fourier modes kept along an axis of length ``size``."""
    return size if modes is None else min(modes, size)


# ---------------------------------------------------------------------------
# AFNO2D — Adaptive Fourier Neural Operator (2-D)
# ---------------------------------------------------------------------------


class AFNO2D(eqx.Module):
    """Spectral token-mixing layer (rfft2 → block-diagonal complex mix → irfft2).

    Faithful, generalized extract of the in-house Equinox ``AFNO2D``
    (``repos/jax_dpot/jax_dpot/model_eqx.py``).  Input is channel-last:
    one unbatched sample ``(H, W, C)`` or a batch ``(B, H, W, C)``; the
    output has the same shape.  The inverse transform projects the zero
    and Nyquist columns of the (possibly non-Hermitian) mixed spectrum
    onto their Hermitian part first (``irfftn_hermitian``), reproducing
    the CPU result on every backend (CHANGELOG 0.2.1).
    """

    width: int = eqx.field(static=True)
    num_blocks: int = eqx.field(static=True)
    modes: Optional[int] = eqx.field(static=True)
    hidden_size_factor: int = eqx.field(static=True)
    sparsity_threshold: float = eqx.field(static=True)
    act: Callable = eqx.field(static=True)

    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray

    def __init__(
        self,
        width: int,
        num_blocks: int = 8,
        modes: Optional[int] = None,
        hidden_size_factor: int = 1,
        sparsity_threshold: float = 0.0,
        act: Callable = _gelu_exact,
        *,
        key: jax.Array,
    ):
        if width % num_blocks != 0:
            raise ValueError(
                f"width {width} should be divisible by num_blocks {num_blocks}"
            )
        self.width = width
        self.num_blocks = num_blocks
        self.modes = modes
        self.hidden_size_factor = hidden_size_factor
        self.sparsity_threshold = sparsity_threshold
        self.act = act

        block_size = width // num_blocks
        scale = 1.0 / (block_size * block_size * hidden_size_factor)

        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.w1 = scale * jax.random.uniform(
            k1, (2, num_blocks, block_size, block_size * hidden_size_factor)
        )
        self.b1 = scale * jax.random.uniform(
            k2, (2, num_blocks, block_size * hidden_size_factor)
        )
        self.w2 = scale * jax.random.uniform(
            k3, (2, num_blocks, block_size * hidden_size_factor, block_size)
        )
        self.b2 = scale * jax.random.uniform(k4, (2, num_blocks, block_size))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """AFNO2D mixing.  ``x``: ``(H, W, C)`` or ``(B, H, W, C)`` channel-last."""
        was_unbatched = x.ndim == 3
        if was_unbatched:
            x = x[None]
        b, h, w, c = x.shape
        x_orig = x
        block_size = c // self.num_blocks

        x_fft = jnp.fft.rfft2(x, axes=(1, 2), norm="ortho")
        x_fft = x_fft.reshape(
            b, x_fft.shape[1], x_fft.shape[2], self.num_blocks, block_size
        )

        o2_real = jnp.zeros(
            (b, x_fft.shape[1], x_fft.shape[2], self.num_blocks, block_size),
            dtype=jnp.float32,
        )
        o2_imag = jnp.zeros_like(o2_real)

        kept_modes_h = (
            x_fft.shape[1] if self.modes is None else min(self.modes, x_fft.shape[1])
        )
        kept_modes_w = (
            x_fft.shape[2] if self.modes is None else min(self.modes, x_fft.shape[2])
        )
        xr = jnp.real(x_fft[:, :kept_modes_h, :kept_modes_w])
        xi = jnp.imag(x_fft[:, :kept_modes_h, :kept_modes_w])

        o1r = self.act(
            jnp.einsum("...bi,bio->...bo", xr, self.w1[0])
            - jnp.einsum("...bi,bio->...bo", xi, self.w1[1])
            + self.b1[0]
        )
        o1i = self.act(
            jnp.einsum("...bi,bio->...bo", xi, self.w1[0])
            + jnp.einsum("...bi,bio->...bo", xr, self.w1[1])
            + self.b1[1]
        )

        o2r = (
            jnp.einsum("...bi,bio->...bo", o1r, self.w2[0])
            - jnp.einsum("...bi,bio->...bo", o1i, self.w2[1])
            + self.b2[0]
        )
        o2i = (
            jnp.einsum("...bi,bio->...bo", o1i, self.w2[0])
            + jnp.einsum("...bi,bio->...bo", o1r, self.w2[1])
            + self.b2[1]
        )

        if self.sparsity_threshold > 0:
            o2r = soft_shrink(o2r, self.sparsity_threshold)
            o2i = soft_shrink(o2i, self.sparsity_threshold)

        o2_real = o2_real.at[:, :kept_modes_h, :kept_modes_w].set(o2r)
        o2_imag = o2_imag.at[:, :kept_modes_h, :kept_modes_w].set(o2i)

        x_fft2 = (o2_real + 1j * o2_imag).reshape(b, x_fft.shape[1], x_fft.shape[2], c)
        # Mixed spectrum may not be Hermitian: project the zero/Nyquist
        # columns onto their Hermitian part so the inverse is defined and
        # matches the CPU (pocketfft) result on every backend.
        x = irfftn_hermitian(x_fft2, s=(h, w), axes=(1, 2), norm="ortho")
        x = x + x_orig

        if was_unbatched:
            x = x[0]
        return x


# ---------------------------------------------------------------------------
# AFNO1D — Adaptive Fourier Neural Operator (1-D)
# ---------------------------------------------------------------------------


class AFNO1D(eqx.Module):
    """Spectral token-mixing layer (rfft → block-diagonal complex mix → irfft).

    The 1-D analogue of :class:`AFNO2D`: input is channel-last, one
    unbatched sample ``(N, C)`` or a batch ``(B, N, C)``; the output has
    the same shape.  The inverse transform projects the zero and Nyquist
    entries of the (possibly non-Hermitian) mixed spectrum onto their
    Hermitian part first (``irfftn_hermitian``), reproducing the CPU
    result on every backend.

    Numerical forward parity with the upstream NVlabs ``AFNO1D``
    (``og_repos/AFNO-transformer/afno/afno1d.py`` @ ``941e924``) is
    verified by ``scripts/compare_afno.py`` under both the NVlabs-default
    (ReLU + softshrink 0.01) and the DPOT-style (exact GELU, no
    softshrink) configurations.
    """

    width: int = eqx.field(static=True)
    num_blocks: int = eqx.field(static=True)
    modes: Optional[int] = eqx.field(static=True)
    hidden_size_factor: int = eqx.field(static=True)
    sparsity_threshold: float = eqx.field(static=True)
    act: Callable = eqx.field(static=True)

    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray

    def __init__(
        self,
        width: int,
        num_blocks: int = 8,
        modes: Optional[int] = None,
        hidden_size_factor: int = 1,
        sparsity_threshold: float = 0.0,
        act: Callable = _gelu_exact,
        *,
        key: jax.Array,
    ):
        if width % num_blocks != 0:
            raise ValueError(
                f"width {width} should be divisible by num_blocks {num_blocks}"
            )
        self.width = width
        self.num_blocks = num_blocks
        self.modes = modes
        self.hidden_size_factor = hidden_size_factor
        self.sparsity_threshold = sparsity_threshold
        self.act = act

        block_size = width // num_blocks
        scale = 1.0 / (block_size * block_size * hidden_size_factor)

        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.w1 = scale * jax.random.uniform(
            k1, (2, num_blocks, block_size, block_size * hidden_size_factor)
        )
        self.b1 = scale * jax.random.uniform(
            k2, (2, num_blocks, block_size * hidden_size_factor)
        )
        self.w2 = scale * jax.random.uniform(
            k3, (2, num_blocks, block_size * hidden_size_factor, block_size)
        )
        self.b2 = scale * jax.random.uniform(k4, (2, num_blocks, block_size))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """AFNO1D mixing.  ``x``: ``(N, C)`` or ``(B, N, C)`` channel-last."""
        was_unbatched = x.ndim == 2
        if was_unbatched:
            x = x[None]
        b, n, c = x.shape
        x_orig = x
        block_size = c // self.num_blocks

        x_fft = jnp.fft.rfft(x, axis=1, norm="ortho")  # (B, N//2+1, C)
        x_fft = x_fft.reshape(b, x_fft.shape[1], self.num_blocks, block_size)

        o2_real = jnp.zeros(
            (b, x_fft.shape[1], self.num_blocks, block_size),
            dtype=jnp.float32,
        )
        o2_imag = jnp.zeros_like(o2_real)

        kept = _kept_modes(x_fft.shape[1], self.modes)
        xr = jnp.real(x_fft[:, :kept])
        xi = jnp.imag(x_fft[:, :kept])

        o2r, o2i = _block_diagonal_mix(
            xr,
            xi,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            self.act,
            self.sparsity_threshold,
        )

        o2_real = o2_real.at[:, :kept].set(o2r)
        o2_imag = o2_imag.at[:, :kept].set(o2i)

        x_fft2 = (o2_real + 1j * o2_imag).reshape(b, x_fft.shape[1], c)
        x = irfftn_hermitian(x_fft2, s=(n,), axes=(1,), norm="ortho")
        x = x + x_orig

        if was_unbatched:
            x = x[0]
        return x


# ---------------------------------------------------------------------------
# AFNO3D — Adaptive Fourier Neural Operator (3-D)
# ---------------------------------------------------------------------------


class AFNO3D(eqx.Module):
    """Spectral token-mixing layer (rfftn → block-diagonal complex mix → irfftn).

    The 3-D analogue of :class:`AFNO2D`: input is channel-last, one
    unbatched sample ``(D, H, W, C)`` or a batch ``(B, D, H, W, C)``; the
    output has the same shape.  The inverse transform projects the zero
    and Nyquist columns of the (possibly non-Hermitian) mixed spectrum
    onto their Hermitian part first (``irfftn_hermitian``), reproducing
    the CPU result on every backend.

    (experimental — no upstream oracle; naive-reference parity)

    NVlabs ships only the 1-D and 2-D AFNOs, so there is **no upstream
    oracle** for this variant.  It is verified against an independently
    written naive PyTorch reference of the paper's equations (rfft3 →
    block-diagonal complex channel mixing → softshrink → irfft3 →
    residual) in ``scripts/compare_afno.py``.
    """

    width: int = eqx.field(static=True)
    num_blocks: int = eqx.field(static=True)
    modes: Optional[int] = eqx.field(static=True)
    hidden_size_factor: int = eqx.field(static=True)
    sparsity_threshold: float = eqx.field(static=True)
    act: Callable = eqx.field(static=True)

    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray

    def __init__(
        self,
        width: int,
        num_blocks: int = 8,
        modes: Optional[int] = None,
        hidden_size_factor: int = 1,
        sparsity_threshold: float = 0.0,
        act: Callable = _gelu_exact,
        *,
        key: jax.Array,
    ):
        if width % num_blocks != 0:
            raise ValueError(
                f"width {width} should be divisible by num_blocks {num_blocks}"
            )
        self.width = width
        self.num_blocks = num_blocks
        self.modes = modes
        self.hidden_size_factor = hidden_size_factor
        self.sparsity_threshold = sparsity_threshold
        self.act = act

        block_size = width // num_blocks
        scale = 1.0 / (block_size * block_size * hidden_size_factor)

        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.w1 = scale * jax.random.uniform(
            k1, (2, num_blocks, block_size, block_size * hidden_size_factor)
        )
        self.b1 = scale * jax.random.uniform(
            k2, (2, num_blocks, block_size * hidden_size_factor)
        )
        self.w2 = scale * jax.random.uniform(
            k3, (2, num_blocks, block_size * hidden_size_factor, block_size)
        )
        self.b2 = scale * jax.random.uniform(k4, (2, num_blocks, block_size))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """AFNO3D mixing.  ``x``: ``(D, H, W, C)`` or ``(B, D, H, W, C)`` channel-last."""
        was_unbatched = x.ndim == 4
        if was_unbatched:
            x = x[None]
        b, d, h, w, c = x.shape
        x_orig = x
        block_size = c // self.num_blocks

        x_fft = jnp.fft.rfftn(x, axes=(1, 2, 3), norm="ortho")  # (B, D, H, W//2+1, C)
        x_fft = x_fft.reshape(
            b,
            x_fft.shape[1],
            x_fft.shape[2],
            x_fft.shape[3],
            self.num_blocks,
            block_size,
        )

        o2_real = jnp.zeros(
            (
                b,
                x_fft.shape[1],
                x_fft.shape[2],
                x_fft.shape[3],
                self.num_blocks,
                block_size,
            ),
            dtype=jnp.float32,
        )
        o2_imag = jnp.zeros_like(o2_real)

        kept_d = _kept_modes(x_fft.shape[1], self.modes)
        kept_h = _kept_modes(x_fft.shape[2], self.modes)
        kept_w = _kept_modes(x_fft.shape[3], self.modes)
        xr = jnp.real(x_fft[:, :kept_d, :kept_h, :kept_w])
        xi = jnp.imag(x_fft[:, :kept_d, :kept_h, :kept_w])

        o2r, o2i = _block_diagonal_mix(
            xr,
            xi,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            self.act,
            self.sparsity_threshold,
        )

        o2_real = o2_real.at[:, :kept_d, :kept_h, :kept_w].set(o2r)
        o2_imag = o2_imag.at[:, :kept_d, :kept_h, :kept_w].set(o2i)

        x_fft2 = (o2_real + 1j * o2_imag).reshape(
            b, x_fft.shape[1], x_fft.shape[2], x_fft.shape[3], c
        )
        x = irfftn_hermitian(x_fft2, s=(d, h, w), axes=(1, 2, 3), norm="ortho")
        x = x + x_orig

        if was_unbatched:
            x = x[0]
        return x


# ---------------------------------------------------------------------------
# Block — GroupNorm + AFNO + MLP with residual (DPOT transformer block)
# ---------------------------------------------------------------------------


def _apply_groupnorm(gn: eqx.nn.GroupNorm, x: jnp.ndarray) -> jnp.ndarray:
    """GroupNorm on channel-last ``(H, W, C)`` or ``(B, H, W, C)`` input.

    ``eqx.nn.GroupNorm`` expects ``(..., C, H, W)``; transpose in and back,
    vmap'ing over the batch axis when present.
    """
    if x.ndim == 3:
        return gn(x.transpose(2, 0, 1)).transpose(1, 2, 0)
    return jax.vmap(lambda v: gn(v.transpose(2, 0, 1)).transpose(1, 2, 0))(x)


def _pointwise(fn: Callable, x: jnp.ndarray) -> jnp.ndarray:
    """Apply ``fn`` along the last axis, vmap'ing over all leading axes."""
    for _ in range(x.ndim - 1):
        fn = jax.vmap(fn)
    return fn(x)


class Block(eqx.Module):
    """AFNO transformer block: GroupNorm → AFNO → GroupNorm → MLP, with residual.

    Faithful port of the in-house ``Block`` from
    ``repos/jax_dpot/jax_dpot/model_eqx.py`` (``mixing_type="afno"``).
    Channel-last input ``(H, W, C)`` or ``(B, H, W, C)``.
    """

    mixing_type: str = eqx.field(static=True)
    double_skip: bool = eqx.field(static=True)
    width: int = eqx.field(static=True)
    act: Callable = eqx.field(static=True)

    norm1: eqx.nn.GroupNorm
    afno: AFNO2D
    norm2: eqx.nn.GroupNorm
    mlp_dense_1: eqx.nn.Linear
    mlp_dense_2: eqx.nn.Linear

    def __init__(
        self,
        mixing_type: str = "afno",
        double_skip: bool = True,
        width: int = 32,
        n_blocks: int = 4,
        mlp_ratio: float = 1.0,
        modes: Optional[int] = None,
        sparsity_threshold: float = 0.0,
        act: Callable = _gelu_exact,
        *,
        key: jax.Array,
    ):
        if mixing_type != "afno":
            raise ValueError(f"Unsupported mixing_type: {mixing_type}")
        self.mixing_type = mixing_type
        self.double_skip = double_skip
        self.width = width
        self.act = act

        k1, k2, k3 = jax.random.split(key, 3)

        # GroupNorm with 8 groups, channels-last (as in the DPOT Block).
        self.norm1 = eqx.nn.GroupNorm(
            groups=8, channels=width, eps=1e-5, channelwise_affine=True
        )
        self.norm2 = eqx.nn.GroupNorm(
            groups=8, channels=width, eps=1e-5, channelwise_affine=True
        )

        self.afno = AFNO2D(
            width=width,
            num_blocks=n_blocks,
            modes=modes,
            sparsity_threshold=sparsity_threshold,
            act=act,
            key=k1,
        )

        hidden = int(width * mlp_ratio)
        self.mlp_dense_1 = eqx.nn.Linear(width, hidden, key=k2)
        self.mlp_dense_2 = eqx.nn.Linear(hidden, width, key=k3)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x

        x = _apply_groupnorm(self.norm1, x)
        x = self.afno(x)

        if self.double_skip:
            x = x + residual
            residual = x

        x = _apply_groupnorm(self.norm2, x)

        # Dense applied pointwise over all spatial positions.
        x = _pointwise(self.mlp_dense_1, x)
        x = self.act(x)
        x = _pointwise(self.mlp_dense_2, x)
        x = x + residual
        return x


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def afno2d(
    width: int = 32,
    num_blocks: int = 8,
    modes: Optional[int] = None,
    hidden_size_factor: int = 1,
    sparsity_threshold: float = 0.0,
    act: Optional[Callable | str] = None,
    *,
    key: Optional[jax.Array] = None,
) -> AFNO2D:
    """Create a 2-D Adaptive Fourier Neural Operator (token-mixing layer).

    Spectral token mixing: ``rfft2`` → block-diagonal complex channel
    mixing in the Fourier domain → optional softshrink → ``irfft2`` →
    residual add.  The inverse transform projects the zero/Nyquist
    columns of the mixed spectrum onto their Hermitian part first, so the
    result is identical on every backend.

    Args:
        width: Channel dimension of the (channel-last) input.
        num_blocks: Number of blocks in the block-diagonal mixing weights
            (higher ⇒ less capacity but fewer parameters).  Must divide ``width``.
        modes: Number of Fourier modes retained per spatial axis; ``None``
            keeps every mode (the NVlabs default behaviour).
        hidden_size_factor: Width factor of the hidden mixing dimension.
        sparsity_threshold: Softshrink threshold on the mixed spectrum
            (``0.0`` disables softshrink, the DPOT convention; ``0.01`` is
            the NVlabs default).
        act: Pointwise activation (callable or name for ``get_activation``);
            default exact GELU (the DPOT convention); ``"relu"`` matches
            the NVlabs reference.
        key: JAX PRNG key (``None`` → ``PRNGKey(0)``).

    Returns:
        An ``equinox.Module`` (AFNO2D).
    """
    from .common import get_activation

    if key is None:
        key = jax.random.PRNGKey(0)
    if act is None:
        act = _gelu_exact
    return AFNO2D(
        width=width,
        num_blocks=num_blocks,
        modes=modes,
        hidden_size_factor=hidden_size_factor,
        sparsity_threshold=sparsity_threshold,
        act=get_activation(act),
        key=key,
    )


def afno1d(
    width: int = 32,
    num_blocks: int = 8,
    modes: Optional[int] = None,
    hidden_size_factor: int = 1,
    sparsity_threshold: float = 0.0,
    act: Optional[Callable | str] = None,
    *,
    key: Optional[jax.Array] = None,
) -> AFNO1D:
    """Create a 1-D Adaptive Fourier Neural Operator (token-mixing layer).

    Spectral token mixing: ``rfft`` → block-diagonal complex channel
    mixing in the Fourier domain → optional softshrink → ``irfft`` →
    residual add.  The inverse transform projects the zero/Nyquist
    entries of the mixed spectrum onto their Hermitian part first, so the
    result is identical on every backend.

    Args:
        width: Channel dimension of the (channel-last) input.
        num_blocks: Number of blocks in the block-diagonal mixing weights
            (higher ⇒ less capacity but fewer parameters).  Must divide ``width``.
        modes: Number of Fourier modes retained along the sequence axis;
            ``None`` keeps every mode (the NVlabs default behaviour).
        hidden_size_factor: Width factor of the hidden mixing dimension.
        sparsity_threshold: Softshrink threshold on the mixed spectrum
            (``0.0`` disables softshrink, the DPOT convention; ``0.01`` is
            the NVlabs default).
        act: Pointwise activation (callable or name for ``get_activation``);
            default exact GELU (the DPOT convention); ``"relu"`` matches
            the NVlabs reference.
        key: JAX PRNG key (``None`` → ``PRNGKey(0)``).

    Returns:
        An ``equinox.Module`` (AFNO1D).
    """
    from .common import get_activation

    if key is None:
        key = jax.random.PRNGKey(0)
    if act is None:
        act = _gelu_exact
    return AFNO1D(
        width=width,
        num_blocks=num_blocks,
        modes=modes,
        hidden_size_factor=hidden_size_factor,
        sparsity_threshold=sparsity_threshold,
        act=get_activation(act),
        key=key,
    )


def afno3d(
    width: int = 32,
    num_blocks: int = 8,
    modes: Optional[int] = None,
    hidden_size_factor: int = 1,
    sparsity_threshold: float = 0.0,
    act: Optional[Callable | str] = None,
    *,
    key: Optional[jax.Array] = None,
) -> AFNO3D:
    """Create a 3-D Adaptive Fourier Neural Operator (token-mixing layer).

    (experimental — no upstream oracle; naive-reference parity)

    Spectral token mixing: ``rfftn`` → block-diagonal complex channel
    mixing in the Fourier domain → optional softshrink → ``irfftn`` →
    residual add.  The inverse transform projects the zero/Nyquist
    columns of the mixed spectrum onto their Hermitian part first, so the
    result is identical on every backend.

    NVlabs ships only the 1-D and 2-D AFNOs, so there is no upstream
    oracle for this variant; it is verified against an independently
    written naive PyTorch reference of the paper's equations by
    ``scripts/compare_afno.py``.

    Args:
        width: Channel dimension of the (channel-last) input.
        num_blocks: Number of blocks in the block-diagonal mixing weights
            (higher ⇒ less capacity but fewer parameters).  Must divide ``width``.
        modes: Number of Fourier modes retained per spatial axis; ``None``
            keeps every mode.
        hidden_size_factor: Width factor of the hidden mixing dimension.
        sparsity_threshold: Softshrink threshold on the mixed spectrum
            (``0.0`` disables softshrink, the DPOT convention).
        act: Pointwise activation (callable or name for ``get_activation``);
            default exact GELU (the DPOT convention).
        key: JAX PRNG key (``None`` → ``PRNGKey(0)``).

    Returns:
        An ``equinox.Module`` (AFNO3D).
    """
    from .common import get_activation

    if key is None:
        key = jax.random.PRNGKey(0)
    if act is None:
        act = _gelu_exact
    return AFNO3D(
        width=width,
        num_blocks=num_blocks,
        modes=modes,
        hidden_size_factor=hidden_size_factor,
        sparsity_threshold=sparsity_threshold,
        act=get_activation(act),
        key=key,
    )


__all__ = [
    "AFNO1D",
    "AFNO2D",
    "AFNO3D",
    "Block",
    "afno1d",
    "afno2d",
    "afno3d",
    "soft_shrink",
]

"""LNO -- Laplace Neural Operator (3-D) (Cao, Goswami, Karniadakis, Nature MI 2024).

**Paper:** Cao et al., *"Laplace Neural Operator for Solving Differential
Equations"* (2024), Nature Machine Intelligence.
https://arxiv.org/abs/2303.10528

Architecture: a per-point lifting MLP, four pole-residue Laplace layers
(each an instance-normalized Laplace spectral convolution in parallel with
a 1x1x1 convolution, ReLU between layers), and a small decoder MLP. The
Laplace transform is taken along the time axis and the two spatial axes of
the input field: the input's 3-D FFT coefficients are the "input residues",
multiplied by a learned rational kernel in the Laplace domain
(residue / ((lambda1 - p1)(lambda2 - p2)(lambda3 - p3))) and transformed
back, while the learned "system poles" p1, p2, p3 and residues produce an
explicit transient response exp(p * grid).

This is a faithful JAX/Equinox port of the upstream
``qianyingcao/Laplace-Neural-Operator`` PyTorch implementation, variant 1:
``3D_shallow/LNO.py`` (trainable poles and residues -- *not* the 2-D Burger
FNO-style steady-state variant). Forward-pass numerical equivalence with the
pinned reference (``og_repos/Laplace-Neural-Operator @ 78c64ef``) is verified
by ``scripts/compare_lno.py``.

.. note::

    The upstream repository (https://github.com/qianyingcao/Laplace-Neural-Operator)
    carries an MIT-style license (see its ``LICENSE``); it is only used as a
    numerical oracle and is never vendored into foundax.

Usage::

    import jax
    from foundax.architectures.lno import lno3d

    model = lno3d(width=8, modes=(2, 2, 2), key=jax.random.PRNGKey(0))
    x = jax.random.normal(jax.random.PRNGKey(1), (16, 16, 16, 1))  # (T, X, Y, C)
    y = model(x)  # (16, 16, 16, 1)
"""

from __future__ import annotations

from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np

from .linear import Linear


def _crand(key, shape) -> jnp.ndarray:
    """Complex64 uniform on the unit square [0, 1) x [0, 1), like ``torch.rand(dtype=torch.cfloat)``."""
    k1, k2 = jax.random.split(key)
    return jax.random.uniform(
        k1, shape, minval=0.0, maxval=1.0
    ) + 1j * jax.random.uniform(k2, shape, minval=0.0, maxval=1.0)


class InstanceNorm3d(eqx.Module):
    """Per-instance, per-channel normalization over the three trailing spatial dims.

    Matches ``torch.nn.InstanceNorm3d`` with its defaults (``affine=False``,
    ``track_running_stats=False``): statistics are always taken from the input
    (in both training and evaluation), the variance is the biased (population)
    variance, and there is no affine map.
    """

    eps: float = eqx.field(static=True)

    def __init__(self, eps: float = 1e-5):
        self.eps = eps

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x: (..., C, T, X, Y) or (C, T, X, Y); statistics over the last three axes
        mean = jnp.mean(x, axis=(-3, -2, -1), keepdims=True)
        var = jnp.var(x, axis=(-3, -2, -1), keepdims=True)
        return (x - mean) * jax.lax.rsqrt(var + self.eps)


class PR3d(eqx.Module):
    """3-D Laplace spectral layer (pole-residue), a port of upstream ``PR3d``.

    Implements the pole-residue mapping of Eq. (31) of the LNO paper. For an
    input field ``x`` of shape ``(B, in, T, X, Y)`` (channels-first, last three
    axes time / two space):

    * the 3-D FFT of ``x`` gives the input residues ``alpha`` and the input
      poles ``omega = fftfreq * 2 pi i`` per axis;
    * the kernel is ``H = residue / ((lambda1 - p1)(lambda2 - p2)(lambda3 - p3))``
      with the learned system poles ``p1, p2, p3`` and ``residue``;
    * the steady-state response is the inverse FFT of ``alpha * H`` (the
      ``output_residue1`` path);
    * the transient response contracts the ``output_residue2 = -alpha * H``
      term against ``exp(p * grid)`` tensored over the modes (``term4``).

    Args:
        in_channels: input channels.
        out_channels: output channels (upstream uses ``in_channels == out_channels``).
        modes1, modes2, modes3: number of learned poles per axis.
    """

    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    modes1: int = eqx.field(static=True)
    modes2: int = eqx.field(static=True)
    modes3: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    pole1: jnp.ndarray  # complex64 (in, out, modes1)
    pole2: jnp.ndarray  # complex64 (in, out, modes2)
    pole3: jnp.ndarray  # complex64 (in, out, modes3)
    residue: jnp.ndarray  # complex64 (in, out, modes1, modes2, modes3)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        modes3: int,
        *,
        key,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels != out_channels:
            raise ValueError(
                f"PR3d requires in_channels == out_channels (got {in_channels} != "
                f"{out_channels}): the transient-response einsum contracts the "
                "channel dims of the residues and the pole exponentials, so "
                "upstream only uses square channel counts (width == width)."
            )
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.scale = 1.0 / (in_channels * out_channels)
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.pole1 = self.scale * _crand(k1, (in_channels, out_channels, modes1))
        self.pole2 = self.scale * _crand(k2, (in_channels, out_channels, modes2))
        self.pole3 = self.scale * _crand(k3, (in_channels, out_channels, modes3))
        self.residue = self.scale * _crand(
            k4, (in_channels, out_channels, modes1, modes2, modes3)
        )

    def __call__(self, x: jnp.ndarray, tt, tx, ty) -> jnp.ndarray:
        """Apply the Laplace layer.

        Args:
            x: ``(B, in, T, X, Y)`` real input field.
            tt, tx, ty: 1-D time/space grids on ``[0, 1]`` of lengths T, X, Y.
        """
        T, X, Y = x.shape[-3], x.shape[-2], x.shape[-1]
        dtt = tt[1] - tt[0]
        dtx = tx[1] - tx[0]
        dty = ty[1] - ty[0]
        two_pi_i = np.complex64(2j * np.pi)
        alpha = jnp.fft.fftn(x, axes=(-3, -2, -1))  # (B, in, T, X, Y) complex
        omega1 = jnp.fft.fftfreq(T, d=dtt) * two_pi_i
        omega2 = jnp.fft.fftfreq(X, d=dtx) * two_pi_i
        omega3 = jnp.fft.fftfreq(Y, d=dty) * two_pi_i
        lam1 = omega1[:, None, None, None]  # (T, 1, 1, 1)
        lam2 = omega2[:, None, None, None]  # (X, 1, 1, 1)
        lam3 = omega3[:, None, None, None]  # (Y, 1, 1, 1)
        d1 = lam1 - self.pole1  # (T, in, out, m1)
        d2 = lam2 - self.pole2  # (X, in, out, m2)
        d3 = lam3 - self.pole3  # (Y, in, out, m3)
        # Eq. (31) kernel: 1 / ((lambda1 - p1)(lambda2 - p2)(lambda3 - p3))
        term1 = 1.0 / jnp.einsum("pbix,qbik,rbio->pqrbixko", d1, d2, d3)
        Hw = jnp.einsum("bixko,pqrbixko->pqrbixko", self.residue, term1)
        # steady-state residues: contract alpha over channels and modes
        out_r1 = jnp.einsum("bioxs,oxsikpqr->bkoxs", alpha, Hw)  # (B, out, T, X, Y)
        out_r2 = jnp.einsum("bioxs,oxsikpqr->bkpqr", alpha, -Hw)  # (B, out, m1, m2, m3)
        x1 = jnp.real(jnp.fft.ifftn(out_r1, s=(T, X, Y), axes=(-3, -2, -1)))
        # transient response: exp(pole * grid), tensored over modes and summed
        e1 = jnp.exp(jnp.einsum("bip,kz->bipz", self.pole1, tt.reshape(1, -1)))
        e2 = jnp.exp(jnp.einsum("biq,kx->biqx", self.pole2, tx.reshape(1, -1)))
        e3 = jnp.exp(jnp.einsum("bim,ky->bimy", self.pole3, ty.reshape(1, -1)))
        term4 = jnp.einsum("bipz,biqx,bimy->bipqmzxy", e1, e2, e3)
        x2 = jnp.einsum("kbpqm,bipqmzxy->kizxy", out_r2, term4)
        x2 = jnp.real(x2) / (Y * X * T)
        return x1 + x2  # (B, out, T, X, Y)


class LNO3d(eqx.Module):
    """3-D Laplace Neural Operator, a port of upstream ``LNO3d`` (variant 1).

    Matches the upstream module of ``3D_shallow/LNO.py``: a per-point lifting
    ``Linear(in_channels + 3, width)`` (input channels plus the 3-D coordinate
    grid), four Laplace layers -- each ``InstanceNorm -> PR3d -> InstanceNorm``
    in parallel with a ``1x1x1 Conv3d``, summed and ReLU'd (except the last) --
    and a two-layer decoder MLP ``Linear(width, hidden) -> ReLU ->
    Linear(hidden, out_channels)``.

    Args:
        in_channels: input channels (upstream uses 1; the 3 grid channels are added internally).
        width: hidden channel width.
        modes1, modes2, modes3: Laplace modes per axis.
        out_channels: output channels (upstream uses 1).
        hidden: hidden width of the decoder MLP (upstream hard-codes 64).
    """

    width: int = eqx.field(static=True)
    modes1: int = eqx.field(static=True)
    modes2: int = eqx.field(static=True)
    modes3: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden: int = eqx.field(static=True)
    fc0: Linear
    convs: list  # 4 x PR3d
    ws: list  # 4 x eqx.nn.Conv3d(width, width, 1)
    norm: InstanceNorm3d
    fc1: Linear
    fc2: Linear

    def __init__(
        self,
        in_channels: int,
        width: int,
        modes1: int,
        modes2: int,
        modes3: int,
        out_channels: int = 1,
        hidden: int = 64,
        *,
        key,
    ):
        self.in_channels = in_channels
        self.width = width
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.out_channels = out_channels
        self.hidden = hidden

        key, k0 = jax.random.split(key)
        self.fc0 = Linear(in_channels + 3, width, key=k0)
        keys = jax.random.split(key, 10)
        self.convs = [
            PR3d(width, width, modes1, modes2, modes3, key=keys[i]) for i in range(4)
        ]
        self.ws = [eqx.nn.Conv3d(width, width, 1, key=keys[4 + i]) for i in range(4)]
        self.norm = InstanceNorm3d()
        self.fc1 = Linear(width, hidden, key=keys[8])
        self.fc2 = Linear(hidden, out_channels, key=keys[9])

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass of one unbatched, channel-last field.

        Args:
            x: ``(T, X, Y, C)`` -- time axis first, then two spatial axes,
                then ``in_channels``. A 3-D input ``(T, X, Y)`` is treated as
                single-channel.

        Returns:
            ``(T, X, Y, out_channels)``.
        """
        if x.ndim == 3:
            x = x[..., None]
        T, X, Y = x.shape[0], x.shape[1], x.shape[2]
        dtype = x.dtype
        # 3-D coordinate grid on [0, 1] (upstream ``get_grid``)
        t = jnp.linspace(0.0, 1.0, T, dtype=dtype)
        sx = jnp.linspace(0.0, 1.0, X, dtype=dtype)
        sy = jnp.linspace(0.0, 1.0, Y, dtype=dtype)
        g_t = jnp.broadcast_to(t[:, None, None, None], (1, T, X, Y, 1))
        g_x = jnp.broadcast_to(sx[None, :, None, None], (1, T, X, Y, 1))
        g_y = jnp.broadcast_to(sy[None, None, :, None], (1, T, X, Y, 1))
        grid = jnp.concatenate([g_t, g_x, g_y], axis=-1)  # (1, T, X, Y, 3)

        x = jnp.concatenate([x[None], grid], axis=-1)  # (1, T, X, Y, C + 3)
        x = self.fc0(x)  # (1, T, X, Y, width)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))  # (1, width, T, X, Y)
        for i in range(4):
            x1 = self.norm(self.convs[i](self.norm(x), t, sx, sy))
            x2 = jax.vmap(self.ws[i])(x)  # eqx Conv3d is unbatched -> vmap
            x = x1 + x2
            if i < 3:
                x = jax.nn.relu(x)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (1, T, X, Y, width)
        x = self.fc1(x)
        x = jax.nn.relu(x)
        x = self.fc2(x)  # (1, T, X, Y, out_channels)
        return x[0]


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def lno3d(
    in_channels: int = 1,
    width: int = 64,
    modes: Sequence[int] = (4, 2, 2),
    out_channels: int = 1,
    hidden: int = 64,
    *,
    key: Optional[jax.Array] = None,
) -> LNO3d:
    """Build a 3-D Laplace Neural Operator (LNO).

    The default hyperparameters match the upstream shallow-water example of
    ``3D_shallow/LNO.py`` (``width=64``, ``modes=(4, 2, 2)``).

    Args:
        in_channels: number of input channels (the 3 coordinate-grid channels
            are appended internally).
        width: hidden channel width of the Laplace layers.
        modes: ``(modes1, modes2, modes3)`` Laplace modes along the time and
            two spatial axes.
        out_channels: number of output channels.
        hidden: hidden width of the decoder MLP (upstream hard-codes 64).
        key: JAX PRNG key.

    Returns:
        An :class:`LNO3d` model mapping ``(T, X, Y, in_channels)`` to
        ``(T, X, Y, out_channels)``.
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    m1, m2, m3 = modes
    return LNO3d(
        in_channels,
        width,
        m1,
        m2,
        m3,
        out_channels=out_channels,
        hidden=hidden,
        key=key,
    )


__all__ = [
    "InstanceNorm3d",
    "PR3d",
    "LNO3d",
    "lno3d",
]

"""LNO -- Laplace Neural Operator (Cao, Goswami, Karniadakis, Nature MI 2024).

**Paper:** Cao et al., *"Laplace Neural Operator for Solving Differential
Equations"* (2024), Nature Machine Intelligence.
https://arxiv.org/abs/2303.10528

Architecture: a per-point lifting MLP, pole-residue Laplace layers (each a
Laplace spectral convolution in parallel with a 1x1 convolution), and a small
decoder MLP. The Laplace transform is taken along the axes of the input field:
the input's FFT coefficients are the "input residues", multiplied by a learned
rational kernel in the Laplace domain
(residue / ((lambda1 - p1)(lambda2 - p2)(lambda3 - p3))) and transformed
back, while the learned "system poles" p1, p2, ... and residues produce an
explicit transient response exp(p * grid).

Three dimensional variants are provided, each a faithful JAX/Equinox port of
the ``qianyingcao/Laplace-Neural-Operator`` PyTorch implementation:

* :class:`LNO3d` -- the 3-D shallow-water operator (``3D_shallow/LNO.py``,
  variant 1: four trainable-pole Laplace layers, instance norm, ReLU).
* :class:`LNO1d` -- the ODE-style 1-D operator embedded in the 1-D problem
  scripts (canonical oracle ``1D_Duffing_c0/main.py``; ``PR`` identical across
  all six 1-D folders; the ``1D_Pendulum_*`` / ``1D_Lorenz_*`` variants add a
  grid channel and / or a tanh activation via ``use_grid`` / ``activation``).
* :class:`LNO2d` -- the 2-D PDE operator of ``2D_Beam/main.py`` (variant 1,
  byte-identical across ``2D_Beam`` / ``2D_Diffusion`` / ``2D_Reac_diffusion``;
  note the 2-D pole sign convention ``Pk = +Hw``). The 2-D Burger folder is the
  *variant-2* FNO-style steady-state LNO and is not ported.

Forward-pass numerical equivalence with the pinned reference
(``og_repos/Laplace-Neural-Operator @ 78c64ef``) is verified by
``scripts/compare_lno.py`` for all three dimensions.

.. note::

    The upstream repository (https://github.com/qianyingcao/Laplace-Neural-Operator)
    carries an MIT-style license (see its ``LICENSE``); it is only used as a
    numerical oracle and is never vendored into foundax.

Usage::

    import jax
    from foundax.architectures.lno import lno1d, lno2d, lno3d

    m1d = lno1d(width=8, modes=16, key=jax.random.PRNGKey(0))
    u = jax.random.normal(jax.random.PRNGKey(1), (64, 1))  # (T, C)
    y1d = m1d(u)  # (64, 1)

    m2d = lno2d(width=16, modes=(4, 4), key=jax.random.PRNGKey(0))
    v = jax.random.normal(jax.random.PRNGKey(1), (16, 16, 1))  # (X, Y, C)
    y2d = m2d(v)  # (16, 16, 1)

    m3d = lno3d(width=8, modes=(2, 2, 2), key=jax.random.PRNGKey(0))
    w = jax.random.normal(jax.random.PRNGKey(1), (16, 16, 16, 1))  # (T, X, Y, C)
    y3d = m3d(w)  # (16, 16, 16, 1)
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


class InstanceNorm2d(eqx.Module):
    """Per-instance, per-channel normalization over the two trailing spatial dims.

    Matches ``torch.nn.InstanceNorm2d`` with its defaults (``affine=False``,
    ``track_running_stats=False``): statistics are always taken from the input
    (in both training and evaluation), the variance is the biased (population)
    variance, and there is no affine map.
    """

    eps: float = eqx.field(static=True)

    def __init__(self, eps: float = 1e-5):
        self.eps = eps

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x: (..., C, X, Y) or (C, X, Y); statistics over the last two axes
        mean = jnp.mean(x, axis=(-2, -1), keepdims=True)
        var = jnp.var(x, axis=(-2, -1), keepdims=True)
        return (x - mean) * jax.lax.rsqrt(var + self.eps)


class PR1d(eqx.Module):
    """1-D Laplace spectral layer (pole-residue), a port of upstream ``PR``.

    Implements the pole-residue mapping of Eq. (31) of the LNO paper for a
    single (time) axis. For an input field ``x`` of shape ``(B, in, T)``
    (channels-first, last axis time):

    * the 1-D FFT of ``x`` gives the input residues ``alpha`` and the input
      poles ``omega = fftfreq * 2 pi i``;
    * the kernel is ``H = residue / (lambda1 - p1)`` with the learned system
      pole ``p1`` and ``residue``;
    * the steady-state response is the inverse FFT of ``alpha * H``;
    * the transient response contracts ``output_residue2 = -alpha * H``
      against ``exp(p1 * grid)`` (``term2``).

    This is a faithful port of the ``PR`` class embedded in the 1-D problem
    scripts of ``qianyingcao/Laplace-Neural-Operator`` (e.g.
    ``1D_Duffing_c0/main.py``). The ``PR`` class is identical across all six
    1-D example folders (``1D_Duffing_c0/c05``, ``1D_Lorenz_rho5/rho10``,
    ``1D_Pendulum_c0/c05``) up to a cosmetic ``Pk = -Hw`` variable rename;
    ``1D_Duffing_c0`` is used as the canonical oracle.

    Args:
        in_channels: input channels.
        out_channels: output channels (upstream uses ``in_channels == out_channels``).
        modes1: number of learned poles (time axis).
    """

    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    modes1: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    pole: jnp.ndarray  # complex64 (in, out, modes1)
    residue: jnp.ndarray  # complex64 (in, out, modes1)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        *,
        key,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels != out_channels:
            raise ValueError(
                f"PR1d requires in_channels == out_channels (got {in_channels} != "
                f"{out_channels}): the transient-response einsum contracts the "
                "channel dims of the residues and the pole exponentials, so "
                "upstream only uses square channel counts (width == width)."
            )
        self.modes1 = modes1
        self.scale = 1.0 / (in_channels * out_channels)
        k1, k2 = jax.random.split(key)
        self.pole = self.scale * _crand(k1, (in_channels, out_channels, modes1))
        self.residue = self.scale * _crand(k2, (in_channels, out_channels, modes1))

    def __call__(self, x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        """Apply the Laplace layer.

        Args:
            x: ``(B, in, T)`` real input field.
            t: 1-D time grid on ``[0, 1]`` of length T.
        """
        T = x.shape[-1]
        dtt = t[1] - t[0]
        two_pi_i = np.complex64(2j * np.pi)
        alpha = jnp.fft.fft(x, axis=-1)  # (B, in, T) complex
        omega1 = jnp.fft.fftfreq(T, d=dtt) * two_pi_i
        lam1 = omega1[:, None, None, None]  # (T, 1, 1, 1)
        d1 = lam1 - self.pole  # (T, in, out, m1)
        # Eq. (31) kernel: 1 / (lambda1 - p1)
        term1 = 1.0 / d1
        Hw = self.residue * term1  # (T, in, out, m1)
        # steady-state residues: contract alpha over channels and modes
        out_r1 = jnp.einsum("bix,xiok->box", alpha, Hw)  # (B, out, T)
        out_r2 = jnp.einsum("bix,xiok->bok", alpha, -Hw)  # (B, out, m1)
        x1 = jnp.real(jnp.fft.ifft(out_r1, n=T, axis=-1))
        # transient response: exp(pole * grid), contracted over modes
        e1 = jnp.exp(jnp.einsum("bip,kz->bipz", self.pole, t.reshape(1, -1)))
        x2 = jnp.einsum("bix,ioxz->boz", out_r2, e1)
        x2 = jnp.real(x2) / T
        return x1 + x2  # (B, out, T)


class PR2d(eqx.Module):
    """2-D Laplace spectral layer (pole-residue), a port of upstream ``PR2d``.

    Implements the pole-residue mapping of Eq. (31) of the LNO paper for two
    axes. For an input field ``x`` of shape ``(B, in, X, Y)`` (channels-first,
    last two axes location / time):

    * the 2-D FFT of ``x`` gives the input residues ``alpha``;
    * the kernel is ``H = residue / ((lambda1 - p1)(lambda2 - p2))`` with the
      learned system poles ``p1, p2`` and ``residue``;
    * the steady-state response is the inverse FFT of ``alpha * H``;
    * the transient response contracts ``output_residue2 = alpha * H``
      (note: **positive** ``+H`` for the 2-D PDE variant, unlike the 1-D/3-D
      variants which use ``-H``) against ``exp(p1 * grid1) * exp(p2 * grid2)``.

    This is a faithful port of the ``PR2d`` class embedded in
    ``2D_Beam/main.py`` of ``qianyingcao/Laplace-Neural-Operator``; the class
    is byte-identical across the three variant-1 2-D folders (``2D_Beam``,
    ``2D_Diffusion``, ``2D_Reac_diffusion``). The 2-D Burger folder
    (``2D_Burger``) is the *variant-2* FNO-style steady-state LNO and is
    **not** ported here.

    Args:
        in_channels: input channels.
        out_channels: output channels (upstream uses ``in_channels == out_channels``).
        modes1, modes2: number of learned poles per axis.
    """

    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    modes1: int = eqx.field(static=True)
    modes2: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    pole1: jnp.ndarray  # complex64 (in, out, modes1)
    pole2: jnp.ndarray  # complex64 (in, out, modes2)
    residue: jnp.ndarray  # complex64 (in, out, modes1, modes2)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        *,
        key,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels != out_channels:
            raise ValueError(
                f"PR2d requires in_channels == out_channels (got {in_channels} != "
                f"{out_channels}): the transient-response einsum contracts the "
                "channel dims of the residues and the pole exponentials, so "
                "upstream only uses square channel counts (width == width)."
            )
        self.modes1 = modes1
        self.modes2 = modes2
        self.scale = 1.0 / (in_channels * out_channels)
        k1, k2, k3 = jax.random.split(key, 3)
        self.pole1 = self.scale * _crand(k1, (in_channels, out_channels, modes1))
        self.pole2 = self.scale * _crand(k2, (in_channels, out_channels, modes2))
        self.residue = self.scale * _crand(
            k3, (in_channels, out_channels, modes1, modes2)
        )

    def __call__(self, x: jnp.ndarray, tx: jnp.ndarray, ty: jnp.ndarray) -> jnp.ndarray:
        """Apply the Laplace layer.

        Args:
            x: ``(B, in, X, Y)`` real input field (X = location, Y = time).
            tx: 1-D time grid on ``[0, 1]`` of length Y.
            ty: 1-D location grid on ``[0, 1]`` of length X.
        """
        X, Y = x.shape[-2], x.shape[-1]
        dty = ty[1] - ty[0]
        dtx = tx[1] - tx[0]
        two_pi_i = np.complex64(2j * np.pi)
        alpha = jnp.fft.fft2(x, axes=(-2, -1))  # (B, in, X, Y) complex
        omega1 = jnp.fft.fftfreq(X, d=dty) * two_pi_i  # location frequency
        omega2 = jnp.fft.fftfreq(Y, d=dtx) * two_pi_i  # time frequency
        lam1 = omega1[:, None, None, None]  # (X, 1, 1, 1)
        lam2 = omega2[:, None, None, None]  # (Y, 1, 1, 1)
        d1 = lam1 - self.pole1  # (X, in, out, m1)
        d2 = lam2 - self.pole2  # (Y, in, out, m2)
        # Eq. (31) kernel: 1 / ((lambda1 - p1)(lambda2 - p2))
        term1 = 1.0 / jnp.einsum("pbix,qbik->pqbixk", d1, d2)
        Hw = jnp.einsum("bixk,pqbixk->pqbixk", self.residue, term1)
        Pk = Hw  # 2-D PDE variant: Pk = +Hw (upstream comment)
        # steady-state residues: contract alpha over channels and modes
        out_r1 = jnp.einsum("biox,oxikpq->bkox", alpha, Hw)  # (B, out, X, Y)
        out_r2 = jnp.einsum("biox,oxikpq->bkpq", alpha, Pk)  # (B, out, m1, m2)
        x1 = jnp.real(jnp.fft.ifft2(out_r1, s=(X, Y), axes=(-2, -1)))
        # transient response: exp(pole * grid), tensored over modes and summed
        e1 = jnp.exp(jnp.einsum("bip,kz->bipz", self.pole1, ty.reshape(1, -1)))
        e2 = jnp.exp(jnp.einsum("biq,kx->biqx", self.pole2, tx.reshape(1, -1)))
        term3 = jnp.einsum("bipz,biqx->bipqzx", e1, e2)
        x2 = jnp.einsum("kbpq,bipqzx->kizx", out_r2, term3)
        x2 = jnp.real(x2) / (Y * X)
        return x1 + x2  # (B, out, X, Y)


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


class LNO1d(eqx.Module):
    """1-D Laplace Neural Operator, a port of upstream ``LNO1d`` (ODE-style).

    Matches the upstream module embedded in the 1-D problem scripts of
    ``qianyingcao/Laplace-Neural-Operator`` (canonical oracle:
    ``1D_Duffing_c0/main.py``): a per-point lifting ``Linear(in, width)``
    (with an optional 1-D coordinate grid appended, as in the
    ``1D_Pendulum_*`` / ``1D_Lorenz_*`` variants), a **single** Laplace layer
    (``PR1d`` in parallel with a 1x1 ``Conv1d``, summed), and a two-layer
    decoder MLP ``Linear(width, hidden) -> act -> Linear(hidden, out)`` with a
    sinusoidal (or hyperbolic-tangent) activation. Unlike the 3-D operator
    there is no instance normalization and only one spectral layer; the
    upstream ``get_grid`` call is commented out in the Duffing variant (so no
    grid channel is appended by default).

    Args:
        in_channels: input channels (upstream uses 1).
        width: hidden channel width.
        modes1: Laplace modes (time axis).
        out_channels: output channels (upstream uses 1).
        hidden: hidden width of the decoder MLP (upstream hard-codes 128).
        use_grid: append a 1-D coordinate grid channel (``True`` for the
            Pendulum / Lorenz variants, ``False`` for Duffing).
        activation: ``"sin"`` (Duffing / Pendulum) or ``"tanh"`` (Lorenz).
    """

    width: int = eqx.field(static=True)
    modes1: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden: int = eqx.field(static=True)
    use_grid: bool = eqx.field(static=True)
    activation: str = eqx.field(static=True)
    fc0: Linear
    conv0: PR1d
    w0: eqx.nn.Conv1d
    fc1: Linear
    fc2: Linear

    def __init__(
        self,
        in_channels: int,
        width: int,
        modes1: int,
        out_channels: int = 1,
        hidden: int = 128,
        *,
        use_grid: bool = False,
        activation: str = "sin",
        key,
    ):
        self.in_channels = in_channels
        self.width = width
        self.modes1 = modes1
        self.out_channels = out_channels
        self.hidden = hidden
        self.use_grid = use_grid
        if activation not in ("sin", "tanh"):
            raise ValueError(
                f"LNO1d activation must be 'sin' or 'tanh' (got {activation!r})"
            )
        self.activation = activation

        fc0_in = in_channels + (1 if use_grid else 0)
        key, k0, k1, k2, k3, k4 = jax.random.split(key, 6)
        self.fc0 = Linear(fc0_in, width, key=k0)
        self.conv0 = PR1d(width, width, modes1, key=k1)
        self.w0 = eqx.nn.Conv1d(width, width, 1, key=k2)
        self.fc1 = Linear(width, hidden, key=k3)
        self.fc2 = Linear(hidden, out_channels, key=k4)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass of one unbatched, channel-last time series.

        Args:
            x: ``(T, C)`` -- time axis first, then ``in_channels``. A 1-D
                input ``(T,)`` is treated as single-channel.

        Returns:
            ``(T, out_channels)``.
        """
        if x.ndim == 1:
            x = x[..., None]
        T = x.shape[0]
        dtype = x.dtype
        # 1-D time grid on [0, 1] (upstream module-global ``grid_x_train``)
        t = jnp.linspace(0.0, 1.0, T, dtype=dtype)
        if self.use_grid:
            g_t = jnp.broadcast_to(t[None, :, None], (1, T, 1))
            x = jnp.concatenate([x[None], g_t], axis=-1)  # (1, T, C + 1)
        else:
            x = x[None]  # (1, T, C)

        x = self.fc0(x)  # (1, T, width)
        x = jnp.transpose(x, (0, 2, 1))  # (1, width, T)
        x1 = self.conv0(x, t)  # (1, width, T)
        x2 = jax.vmap(self.w0)(x)  # eqx Conv1d is unbatched -> vmap
        x = x1 + x2
        x = jnp.transpose(x, (0, 2, 1))  # (1, T, width)
        x = self.fc1(x)
        x = jnp.sin(x) if self.activation == "sin" else jnp.tanh(x)
        x = self.fc2(x)  # (1, T, out_channels)
        return x[0]


class LNO2d(eqx.Module):
    """2-D Laplace Neural Operator, a port of upstream ``LNO2d`` (variant 1).

    Matches the upstream module of ``2D_Beam/main.py`` (identical across the
    three variant-1 folders ``2D_Beam``, ``2D_Diffusion``, ``2D_Reac_diffusion``):
    a per-point lifting ``Linear(in_channels + 2, width)`` (input channels
    plus the 2-D coordinate grid), a **single** Laplace layer -- each
    ``InstanceNorm2d -> PR2d -> InstanceNorm2d`` in parallel with a 1x1
    ``Conv2d`` on the *un-normalised* input, summed -- and a two-layer decoder
    MLP ``Linear(width, hidden) -> sin -> Linear(hidden, out_channels)``.

    Args:
        in_channels: input channels (upstream uses 1; the 2 grid channels are added internally).
        width: hidden channel width.
        modes1, modes2: Laplace modes along the location and time axes.
        out_channels: output channels (upstream uses 1).
        hidden: hidden width of the decoder MLP (upstream hard-codes 128).
    """

    width: int = eqx.field(static=True)
    modes1: int = eqx.field(static=True)
    modes2: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden: int = eqx.field(static=True)
    fc0: Linear
    conv0: PR2d
    w0: eqx.nn.Conv2d
    norm: InstanceNorm2d
    fc1: Linear
    fc2: Linear

    def __init__(
        self,
        in_channels: int,
        width: int,
        modes1: int,
        modes2: int,
        out_channels: int = 1,
        hidden: int = 128,
        *,
        key,
    ):
        self.in_channels = in_channels
        self.width = width
        self.modes1 = modes1
        self.modes2 = modes2
        self.out_channels = out_channels
        self.hidden = hidden

        key, k0, k1, k2, k3, k4 = jax.random.split(key, 6)
        self.fc0 = Linear(in_channels + 2, width, key=k0)
        self.conv0 = PR2d(width, width, modes1, modes2, key=k1)
        self.w0 = eqx.nn.Conv2d(width, width, 1, key=k2)
        self.norm = InstanceNorm2d()
        self.fc1 = Linear(width, hidden, key=k3)
        self.fc2 = Linear(hidden, out_channels, key=k4)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass of one unbatched, channel-last field.

        Args:
            x: ``(X, Y, C)`` -- location axis first, then time axis, then
                ``in_channels``. A 2-D input ``(X, Y)`` is treated as
                single-channel.

        Returns:
            ``(X, Y, out_channels)``.
        """
        if x.ndim == 2:
            x = x[..., None]
        X, Y = x.shape[0], x.shape[1]
        dtype = x.dtype
        # 2-D coordinate grid on [0, 1] (upstream ``get_grid``)
        sx = jnp.linspace(0.0, 1.0, X, dtype=dtype)  # location
        sy = jnp.linspace(0.0, 1.0, Y, dtype=dtype)  # time
        g_x = jnp.broadcast_to(sx[:, None, None], (1, X, Y, 1))
        g_y = jnp.broadcast_to(sy[None, :, None], (1, X, Y, 1))
        grid = jnp.concatenate([g_x, g_y], axis=-1)  # (1, X, Y, 2)

        x = jnp.concatenate([x[None], grid], axis=-1)  # (1, X, Y, C + 2)
        x = self.fc0(x)  # (1, X, Y, width)
        x = jnp.transpose(x, (0, 3, 1, 2))  # (1, width, X, Y)
        # tx = time grid (length Y), ty = location grid (length X)
        x1 = self.norm(self.conv0(self.norm(x), sy, sx))
        x2 = jax.vmap(self.w0)(x)  # raw w0 on the un-normalised input
        x = x1 + x2
        x = jnp.transpose(x, (0, 2, 3, 1))  # (1, X, Y, width)
        x = self.fc1(x)
        x = jnp.sin(x)
        x = self.fc2(x)  # (1, X, Y, out_channels)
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


def lno1d(
    in_channels: int = 1,
    width: int = 4,
    modes: int = 16,
    out_channels: int = 1,
    hidden: int = 128,
    *,
    use_grid: bool = False,
    activation: str = "sin",
    key: Optional[jax.Array] = None,
) -> LNO1d:
    """Build a 1-D Laplace Neural Operator (LNO).

    The default hyperparameters match the upstream Duffing example of
    ``1D_Duffing_c0/main.py`` (``width=4``, ``modes=16``, no grid, ``sin``).

    Args:
        in_channels: number of input channels. With ``use_grid=True`` one
            coordinate-grid channel is appended internally (as in the
            upstream Pendulum / Lorenz variants).
        width: hidden channel width of the Laplace layer.
        modes: Laplace modes along the time axis.
        out_channels: number of output channels.
        hidden: hidden width of the decoder MLP (upstream hard-codes 128).
        use_grid: append the 1-D coordinate grid (upstream Pendulum / Lorenz
            variants); the Duffing variant leaves it out.
        activation: ``"sin"`` (Duffing / Pendulum) or ``"tanh"`` (Lorenz).
        key: JAX PRNG key.

    Returns:
        An :class:`LNO1d` model mapping ``(T, in_channels)`` to
        ``(T, out_channels)``.
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    return LNO1d(
        in_channels,
        width,
        modes,
        out_channels=out_channels,
        hidden=hidden,
        use_grid=use_grid,
        activation=activation,
        key=key,
    )


def lno2d(
    in_channels: int = 1,
    width: int = 16,
    modes: Sequence[int] = (4, 4),
    out_channels: int = 1,
    hidden: int = 128,
    *,
    key: Optional[jax.Array] = None,
) -> LNO2d:
    """Build a 2-D Laplace Neural Operator (LNO), variant 1.

    The default hyperparameters match the upstream beam example of
    ``2D_Beam/main.py`` (``width=16``, ``modes=(4, 4)``).

    Args:
        in_channels: number of input channels (the 2 coordinate-grid channels
            are appended internally).
        width: hidden channel width of the Laplace layer.
        modes: ``(modes1, modes2)`` Laplace modes along the location and time
            axes.
        out_channels: number of output channels.
        hidden: hidden width of the decoder MLP (upstream hard-codes 128).
        key: JAX PRNG key.

    Returns:
        An :class:`LNO2d` model mapping ``(X, Y, in_channels)`` to
        ``(X, Y, out_channels)``.
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    m1, m2 = modes
    return LNO2d(
        in_channels,
        width,
        m1,
        m2,
        out_channels=out_channels,
        hidden=hidden,
        key=key,
    )


__all__ = [
    "InstanceNorm2d",
    "InstanceNorm3d",
    "PR1d",
    "PR2d",
    "PR3d",
    "LNO1d",
    "LNO2d",
    "LNO3d",
    "lno1d",
    "lno2d",
    "lno3d",
]

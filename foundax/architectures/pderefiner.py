"""PDERefiner -- conditioned U-Net denoiser (1-D/2-D/3-D) + deterministic refinement loop.

**Paper:** Lippe, Veeling, Perdikaris, Putzky, Welling, *"PDE-Refiner:
Achieving Accurate Long Rollouts Using Neural PDE Solvers"* (NeurIPS
2023). https://arxiv.org/abs/2308.05732

This module ports the *learned part* of PDE-Refiner to Equinox: the
conditioned U-Net denoiser (1-D/2-D/3-D) and the deterministic
DDPMScheduler refinement loop it is trained and sampled with.  The
reference is the PyTorch implementation in the Microsoft ``pdearena``
repository (pinned commit ``78a8b03``, https://github.com/microsoft/pdearena,
**MIT**), specifically:

* the conditioned denoisers
  ``pdearena.modules.conditioned.twod_unet.Unet`` (2-D) and
  ``pdearena.modules.conditioned.oned_unet.Unet`` (1-D, the ``_mode='1D'``
  path of ``pdearena.models.pderefiner.PDERefiner``).  The 2-D PDERefiner
  configuration is ``norm=True, mid_attn=True, use1x1=True``,
  ``param_conditioning="scalar"``; the 1-D defaults of :func:`pderefiner1d`
  mirror the paper's Kuramoto-Sivashinsky 1-D benchmark configuration
  (``Unetmod-1d-64``: 64 hidden channels, norm on, no mid-attention, no
  1x1, ``param_conditioning="scalar_2"``, ``padding_mode="circular"``);
* the deterministic refinement schedule from
  ``pdearena/models/pderefiner.py``: trained betas
  ``min_noise_std ** (k / num_refinement_steps)`` (``min_noise_std=4e-7``,
  ``num_refinement_steps=3``), ``num_train_timesteps=4``,
  ``prediction_type="v_prediction"``, ``clip_sample=False`` (diffusers
  0.17.1 semantics), refinement timesteps ``[3, 2, 1, 0]`` and the time
  multiplier ``1000 / num_refinement_steps``.

Numerical parity against the upstream PyTorch model (tensor-by-tensor
weight transfer, identical input) is verified by
``scripts/compare_pderefiner.py`` for the 2-D and 1-D variants; this
module is an independent re-implementation and never copies upstream
source.

**3-D variant (experimental).**  ``pderefiner3d`` / ``CondUnet3D`` has **no
upstream oracle** -- pdearena has no conditioned 3-D U-Net (its
``threed.py`` is a Maxwell-ResNet, a different architecture).  It is
verified only against an independently written naive PyTorch reference
(the 2-D upstream code generalized to 3-D axes) in the compare script,
and must be treated as **experimental**: *(experimental -- no upstream
oracle; naive-reference parity)*.

Conventions (foundax): one unbatched channel-last sample.  The denoiser
input is ``x`` of shape ``(T_in, *spatial, C_in)`` (time-leading,
channel-last; spatial is ``(L,)`` for 1-D, ``(H, W)`` for 2-D,
``(D, H, W)`` for 3-D); ``time`` is the *already scaled* diffusion time
(``k * 1000/num_refinement_steps``, a scalar) and ``z`` the PDE
parameter(s) (a scalar for ``"scalar"`` conditioning, a length-``n``
vector for ``"scalar_n"``, or ``None``).  The output is
``(T_out, *spatial, C_out)`` with ``T_out = time_future``.

.. note::

    To mirror the upstream training-time behaviour, the second
    convolution of every residual block and the final output convolution
    are **zero-initialised** (the upstream ``zero_module``), so a
    freshly-initialised denoiser maps everything to zero until trained.
    The parity script replaces those (and every other) weights with the
    transferred upstream values before comparing.

Usage::

    import jax
    import jax.numpy as jnp
    from foundax.architectures.pderefiner import pderefiner2d, pderefiner1d

    model = pderefiner2d(key=jax.random.PRNGKey(0))
    z = 0.001                                                    # viscosity
    x_in = jax.random.normal(jax.random.PRNGKey(1), (2, 16, 16, 1))
    pred = model.denoise(x_in, time=2 * model.time_multiplier, z=z)  # (1, 16, 16, 1)

    ks1d = pderefiner1d(key=jax.random.PRNGKey(0))   # KS-1D config (scalar_2, circular)
    z2 = jnp.array([0.001, 0.002])                   # viscosity, forcing amplitude
    x_1d = jax.random.normal(jax.random.PRNGKey(1), (2, 128, 1))
    pred1 = ks1d.denoise(x_1d, time=2 * ks1d.time_multiplier, z=z2)  # (1, 128, 1)
"""

from __future__ import annotations

import functools
from typing import Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp

from .common import Constant
from .linear import Linear

# torch ``nn.GELU()`` is the exact (erf) GELU; jax's default is the tanh
# approximation, so pin approximate=False for parity.
_gelu_exact = functools.partial(jax.nn.gelu, approximate=False)


# ---------------------------------------------------------------------------
# small building blocks
# ---------------------------------------------------------------------------


def fourier_embedding(time, dim: int, max_period: float = 10000.0) -> jnp.ndarray:
    """Sinusoidal time embedding, cos-first, matching the upstream helper.

    ``time`` is a scalar (one unbatched sample) or a vector; the result is
    ``(dim,)`` for a scalar input and ``(..., dim)`` otherwise.  Frequencies
    are ``max_period ** (-i / (dim // 2))`` (the upstream formula, no extra
    scaling -- callers pass the already-scaled time).
    """
    half = dim // 2
    freqs = jnp.exp(
        -jnp.log(jnp.asarray(max_period, jnp.float32))
        * jnp.arange(0, half, dtype=jnp.float32)
        / half
    )
    args = jnp.asarray(time, jnp.float32) * freqs
    embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)])
    if dim % 2:
        embedding = jnp.concatenate([embedding, jnp.zeros_like(embedding[:1])])
    return embedding


class _TimeEmbed(eqx.Module):
    """``Linear(dim -> 4dim) -> GELU -> Linear(4dim -> 4dim)`` (upstream ``time_embed``)."""

    linear1: Linear
    linear2: Linear

    def __init__(self, dim: int, *, key):
        k1, k2 = jax.random.split(key)
        self.linear1 = Linear(dim, 4 * dim, key=k1)
        self.linear2 = Linear(4 * dim, 4 * dim, key=k2)

    def __call__(self, emb: jnp.ndarray) -> jnp.ndarray:
        return self.linear2(_gelu_exact(self.linear1(emb)))


def _dim_numbers(ndim: int) -> Tuple[str, str, str]:
    """jax ``conv_general_dilated`` dimension numbers for one channel-last sample."""
    return {
        1: ("NWC", "WIO", "NWC"),
        2: ("NHWC", "HWIO", "NHWC"),
        3: ("NHWDC", "HWDIO", "NHWDC"),
    }[ndim]


class _Conv(eqx.Module):
    """nd-D convolution on channel-last data with explicit padding (torch-style).

    Weight layout ``(k..., in, out)`` (spatial kernel dims first) matches the
    foundax convention and the ``scripts/_pt2eqx.py`` copiers.  With
    ``padding_mode="zeros"`` the padding is applied as ``pad`` zeros on both
    sides of each spatial axis, exactly like ``torch.nn.ConvNd(..., padding=pad)``
    (jax ``"SAME"`` would pad asymmetrically for stride 2).  With
    ``padding_mode="circular"`` the input is wrap-padded by ``pad`` on both
    sides and a VALID convolution runs -- numerically identical to
    ``torch.nn.ConvNd(..., padding_mode="circular")`` (used by the pdearena
    Kuramoto-Sivashinsky 1-D benchmark).
    """

    weight: jnp.ndarray  # (k..., in, out)
    bias: Optional[jnp.ndarray]
    kernel: Tuple[int, ...] = eqx.field(static=True)
    strides: Tuple[int, ...] = eqx.field(static=True)
    pad: int = eqx.field(static=True)
    padding_mode: str = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        strides: Union[int, Tuple[int, ...]] = 1,
        pad: int = 0,
        use_bias: bool = True,
        padding_mode: str = "zeros",
        ndim: int = 2,
        *,
        key,
    ):
        ks = (
            (kernel_size,) * ndim
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        ss = (strides,) * ndim if isinstance(strides, int) else tuple(strides)
        if len(ks) != ndim or len(ss) != ndim:
            raise ValueError(f"kernel/strides length must equal ndim={ndim}")
        if padding_mode not in ("zeros", "circular"):
            raise NotImplementedError(f"padding_mode {padding_mode!r} not implemented")
        self.kernel = ks
        self.strides = ss
        self.pad = pad
        self.padding_mode = padding_mode
        self.ndim = ndim
        fan_in = in_channels * int(jnp.prod(jnp.asarray(ks, jnp.float32)))
        std = 1.0 / jnp.sqrt(jnp.asarray(fan_in, jnp.float32))
        wkey, bkey = jax.random.split(key)
        self.weight = jax.random.normal(wkey, ks + (in_channels, out_channels)) * std
        self.bias = jnp.zeros(out_channels) if use_bias else None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        was_unbatched = x.ndim == self.ndim + 1
        if was_unbatched:
            x = x[None]
        p = self.pad
        if self.padding_mode == "zeros":
            padding = ((p, p),) * self.ndim
            y = jax.lax.conv_general_dilated(
                x,
                self.weight,
                self.strides,
                padding,
                dimension_numbers=_dim_numbers(self.ndim),
            )
        else:  # circular
            if p:
                pads = ((0, 0),) + ((p, p),) * self.ndim + ((0, 0),)
                x = jnp.pad(x, pads, mode="wrap")
            y = jax.lax.conv_general_dilated(
                x,
                self.weight,
                self.strides,
                "VALID",
                dimension_numbers=_dim_numbers(self.ndim),
            )
        if self.bias is not None:
            y = y + self.bias
        if was_unbatched:
            y = y[0]
        return y


class _Conv1d(_Conv):
    """1-D convolution (channel-last: ``(B, L, C)`` or ``(L, C)``)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 1)
        super().__init__(*args, **kwargs)


class _Conv2d(_Conv):
    """2-D convolution (channel-last: ``(B, H, W, C)`` or ``(H, W, C)``)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 2)
        super().__init__(*args, **kwargs)


class _Conv3d(_Conv):
    """3-D convolution (channel-last: ``(B, D, H, W, C)`` or ``(D, H, W, C)``)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 3)
        super().__init__(*args, **kwargs)


class _ConvTranspose(eqx.Module):
    """nd-D transposed convolution, ``torch.nn.ConvTransposeNd(k, s, p)``.

    Implemented as zero-interleave + pad + unit-stride correlation with the
    spatially flipped kernel -- numerically identical to PyTorch's
    ``ConvTransposeNd`` (verified to float32 noise; jax's native
    ``conv_transpose`` pads asymmetrically and does not match).  Weight
    layout ``(k..., in, out)`` mirrors the torch state dict transposed.
    """

    weight: jnp.ndarray  # (k..., in, out)
    bias: Optional[jnp.ndarray]
    kernel: Tuple[int, ...] = eqx.field(static=True)
    strides: Tuple[int, ...] = eqx.field(static=True)
    pad: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 4,
        strides: Union[int, Tuple[int, ...]] = 2,
        pad: int = 1,
        use_bias: bool = True,
        ndim: int = 2,
        *,
        key,
    ):
        ks = (
            (kernel_size,) * ndim
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        ss = (strides,) * ndim if isinstance(strides, int) else tuple(strides)
        if len(ks) != ndim or len(ss) != ndim:
            raise ValueError(f"kernel/strides length must equal ndim={ndim}")
        self.kernel = ks
        self.strides = ss
        self.pad = pad
        self.ndim = ndim
        fan_in = in_channels * int(jnp.prod(jnp.asarray(ks, jnp.float32)))
        std = 1.0 / jnp.sqrt(jnp.asarray(fan_in, jnp.float32))
        wkey, bkey = jax.random.split(key)
        self.weight = jax.random.normal(wkey, ks + (in_channels, out_channels)) * std
        self.bias = jnp.zeros(out_channels) if use_bias else None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        was_unbatched = x.ndim == self.ndim + 1
        if was_unbatched:
            x = x[None]
        kernel, strides = self.kernel, self.strides
        p = self.pad
        B = x.shape[0]
        C = x.shape[-1]
        spatial = x.shape[1:-1]
        # zero-interleave: x lands on every-strides positions of a grid
        grid = tuple(L * s - 1 for L, s in zip(spatial, strides))
        xup = jnp.zeros((B,) + grid + (C,))
        idx = (
            (slice(None),)
            + tuple(slice(0, L * s, s) for L, s in zip(spatial, strides))
            + (slice(None),)
        )
        xup = xup.at[idx].set(x)
        # pad (k - 1 - p) zeros on each spatial side
        pads = ((0, 0),) + tuple((k - 1 - p, k - 1 - p) for k in kernel) + ((0, 0),)
        xp = jnp.pad(xup, pads)
        # unit-stride correlation with the flipped kernel (flip every spatial axis)
        w = self.weight
        for ax in range(self.ndim):
            w = jnp.flip(w, axis=ax)
        y = jax.lax.conv_general_dilated(
            xp, w, (1,) * self.ndim, "VALID", dimension_numbers=_dim_numbers(self.ndim)
        )
        if self.bias is not None:
            y = y + self.bias
        if was_unbatched:
            y = y[0]
        return y


class _ConvTranspose1d(_ConvTranspose):
    """1-D transposed convolution (channel-last)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 1)
        super().__init__(*args, **kwargs)


class _ConvTranspose2d(_ConvTranspose):
    """2-D transposed convolution (channel-last)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 2)
        super().__init__(*args, **kwargs)


class _ConvTranspose3d(_ConvTranspose):
    """3-D transposed convolution (channel-last)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 3)
        super().__init__(*args, **kwargs)


class _GroupNorm(eqx.Module):
    """GroupNorm over the grid and channel groups of one channel-last sample.

    Matches ``torch.nn.GroupNorm(groups, channels, eps=1e-5)`` applied to a
    channel-last tensor (per-sample statistics, per-channel affine).  The
    input is one unbatched sample ``(spatial..., C)`` of any spatial rank
    (vmap supplies batching).
    """

    weight: jnp.ndarray
    bias: jnp.ndarray
    groups: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(self, channels: int, groups: int = 1, eps: float = 1e-5):
        self.groups = groups
        self.eps = eps
        self.weight = jnp.ones(channels)
        self.bias = jnp.zeros(channels)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        g = self.groups
        c = x.shape[-1]
        y = x.reshape(x.shape[:-1] + (g, c // g))
        axes = tuple(range(x.ndim - 1)) + (-1,)
        mean = jnp.mean(y, axis=axes, keepdims=True)
        var = jnp.var(y, axis=axes, keepdims=True)
        y = (y - mean) * jax.lax.rsqrt(var + self.eps)
        y = y.reshape(x.shape)
        return y * self.weight + self.bias


# ---------------------------------------------------------------------------
# conditioned U-Net blocks (upstream pdearena.modules.conditioned.{oned,twod}_unet)
# ---------------------------------------------------------------------------


class CondResidualBlock(eqx.Module):
    """Wide residual block with conditioning (``ResidualBlock`` upstream).

    ``conv1`` is a 3-kernel convolution, ``conv2`` a *zero-initialised* 3-kernel
    convolution (upstream ``zero_module``), with the conditioning embedding
    added to the first branch (``use_scale_shift_norm=False`` path -- the
    configuration used by PDERefiner).  GroupNorm with ``groups=1`` is
    applied when ``norm=True``.  ``ndim`` selects the spatial dimension of
    the convolutions.
    """

    conv1: _Conv
    conv2: _Conv
    shortcut: Optional[_Conv]
    norm1: Optional[_GroupNorm]
    norm2: Optional[_GroupNorm]
    cond_emb: Linear

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_channels: int,
        activation: str = "gelu",
        norm: bool = False,
        n_groups: int = 1,
        ndim: int = 2,
        padding_mode: str = "zeros",
        *,
        key,
    ):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        self.conv1 = _Conv(
            in_channels,
            out_channels,
            3,
            1,
            1,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k1,
        )
        self.conv2 = _Conv(
            out_channels,
            out_channels,
            3,
            1,
            1,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k2,
        )
        # zero_module: conv2 stays at zero at init (matches upstream)
        self.conv2 = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            self.conv2,
            (jnp.zeros_like(self.conv2.weight), jnp.zeros_like(self.conv2.bias)),
        )
        if in_channels != out_channels:
            self.shortcut = _Conv(
                in_channels,
                out_channels,
                1,
                1,
                0,
                ndim=ndim,
                padding_mode=padding_mode,
                key=k3,
            )
        else:
            self.shortcut = None
        self.norm1 = _GroupNorm(in_channels, n_groups) if norm else None
        self.norm2 = _GroupNorm(out_channels, n_groups) if norm else None
        self.cond_emb = Linear(cond_channels, out_channels, key=k5)

    def __call__(self, x: jnp.ndarray, emb: jnp.ndarray) -> jnp.ndarray:
        h = self.conv1(_gelu_exact(self.norm1(x)) if self.norm1 is not None else x)
        emb_out = self.cond_emb(emb)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[None, ...]
        h = h + emb_out
        h = self.conv2(_gelu_exact(self.norm2(h)) if self.norm2 is not None else h)
        if self.shortcut is not None:
            h = h + self.shortcut(x)
        else:
            h = h + x
        return h


class AttentionBlock(eqx.Module):
    """Spatial self-attention over all grid points (``AttentionBlock`` upstream).

    .. note::

        The upstream block *constructs* a ``GroupNorm`` (``self.norm``)
        but never applies it in ``forward``; we faithfully reproduce the
        forward math (GroupNorm-less) and omit the dead parameters.  The
        grid is flattened into ``seq`` tokens -- for 1-D inputs upstream
        pretends a height of 1 (``unsqueeze(2)``) and the flat view is
        identical for every spatial rank.
    """

    projection: Linear
    output: Linear
    scale: float = eqx.field(static=True)
    n_heads: int = eqx.field(static=True)
    d_k: int = eqx.field(static=True)

    def __init__(
        self, n_channels: int, n_heads: int = 1, d_k: Optional[int] = None, *, key
    ):
        if d_k is None:
            d_k = n_channels
        k1, k2 = jax.random.split(key)
        self.n_heads = n_heads
        self.d_k = d_k
        self.projection = Linear(n_channels, n_heads * d_k * 3, key=k1)
        self.output = Linear(n_heads * d_k, n_channels, key=k2)
        self.scale = d_k**-0.5

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        C = x.shape[-1]
        tok = x.reshape(-1, C)
        qkv = self.projection(tok).reshape(-1, self.n_heads, 3 * self.d_k)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        attn = jnp.einsum("ihd,jhd->ijh", q, k) * self.scale
        attn = jax.nn.softmax(attn, axis=0)
        res = jnp.einsum("ijh,jhd->ihd", attn, v)
        res = res.reshape(-1, self.n_heads * self.d_k)
        res = self.output(res)
        res = res + tok
        return res.reshape(x.shape)


class _DownBlock(eqx.Module):
    res: CondResidualBlock
    attn: Optional[AttentionBlock]

    def __init__(
        self,
        in_channels,
        out_channels,
        cond_channels,
        has_attn=False,
        norm=False,
        ndim=2,
        padding_mode="zeros",
        *,
        key,
    ):
        k1, k2 = jax.random.split(key)
        self.res = CondResidualBlock(
            in_channels,
            out_channels,
            cond_channels,
            norm=norm,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k1,
        )
        self.attn = AttentionBlock(out_channels, key=k2) if has_attn else None

    def __call__(self, x, emb):
        x = self.res(x, emb)
        if self.attn is not None:
            x = self.attn(x)
        return x


class _UpBlock(eqx.Module):
    res: CondResidualBlock
    attn: Optional[AttentionBlock]

    def __init__(
        self,
        in_channels,
        out_channels,
        cond_channels,
        has_attn=False,
        norm=False,
        ndim=2,
        padding_mode="zeros",
        *,
        key,
    ):
        k1, k2 = jax.random.split(key)
        self.res = CondResidualBlock(
            in_channels + out_channels,
            out_channels,
            cond_channels,
            norm=norm,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k1,
        )
        self.attn = AttentionBlock(out_channels, key=k2) if has_attn else None

    def __call__(self, x, emb):
        x = self.res(x, emb)
        if self.attn is not None:
            x = self.attn(x)
        return x


class _MiddleBlock(eqx.Module):
    res1: CondResidualBlock
    attn: Optional[AttentionBlock]
    res2: CondResidualBlock

    def __init__(
        self,
        n_channels,
        cond_channels,
        has_attn=False,
        norm=False,
        ndim=2,
        padding_mode="zeros",
        *,
        key,
    ):
        k1, k2, k3 = jax.random.split(key, 3)
        self.res1 = CondResidualBlock(
            n_channels,
            n_channels,
            cond_channels,
            norm=norm,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k1,
        )
        self.attn = AttentionBlock(n_channels, key=k2) if has_attn else None
        self.res2 = CondResidualBlock(
            n_channels,
            n_channels,
            cond_channels,
            norm=norm,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k3,
        )

    def __call__(self, x, emb):
        x = self.res1(x, emb)
        if self.attn is not None:
            x = self.attn(x)
        x = self.res2(x, emb)
        return x


class _Downsample(eqx.Module):
    """nd-D 3-kernel stride-2 convolution, padding 1 (upstream ``Downsample``)."""

    conv: _Conv

    def __init__(self, n_channels, ndim=2, padding_mode="zeros", *, key):
        self.conv = _Conv(
            n_channels,
            n_channels,
            3,
            2,
            1,
            ndim=ndim,
            padding_mode=padding_mode,
            key=key,
        )

    def __call__(self, x):
        return self.conv(x)


class _Upsample(eqx.Module):
    """nd-D 4-kernel stride-2 transposed convolution, padding 1 (upstream ``Upsample``)."""

    conv: _ConvTranspose

    def __init__(self, n_channels, ndim=2, *, key):
        self.conv = _ConvTranspose(n_channels, n_channels, 4, 2, 1, ndim=ndim, key=key)

    def __call__(self, x):
        return self.conv(x)


# ---------------------------------------------------------------------------
# the conditioned nd-D U-Net denoiser
# ---------------------------------------------------------------------------


class CondUnet(eqx.Module):
    """Conditioned nd-D U-Net denoiser (upstream ``...conditioned.{oned,twod}_unet.Unet``).

    One unbatched channel-last sample: input ``x`` of shape
    ``(T_in, *spatial, C_in)`` (spatial is ``(L,)`` for 1-D, ``(H, W)`` for
    2-D, ``(D, H, W)`` for 3-D), scalar diffusion time ``time`` (already
    scaled by the caller) and optional PDE parameter(s) ``z``; output
    ``(T_out, *spatial, C_out)``.
    """

    time_embed: _TimeEmbed
    pde_embed: Optional[Tuple[_TimeEmbed, ...]]
    image_proj: _Conv
    down: Tuple[Union[_DownBlock, _Downsample], ...]
    middle: _MiddleBlock
    up: Tuple[Union[_UpBlock, _Upsample], ...]
    norm: Optional[_GroupNorm]
    final: _Conv
    # static configuration
    n_input_scalar_components: int = eqx.field(static=True)
    n_input_vector_components: int = eqx.field(static=True)
    n_output_scalar_components: int = eqx.field(static=True)
    n_output_vector_components: int = eqx.field(static=True)
    time_history: int = eqx.field(static=True)
    time_future: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)
    param_conditioning: Optional[str] = eqx.field(static=True)
    norm_on: bool = eqx.field(static=True)
    ch_mults: Tuple[int, ...] = eqx.field(static=True)
    is_attn: Tuple[bool, ...] = eqx.field(static=True)
    mid_attn: bool = eqx.field(static=True)
    n_blocks: int = eqx.field(static=True)
    use1x1: bool = eqx.field(static=True)
    ndim: int = eqx.field(static=True)
    padding_mode: str = eqx.field(static=True)

    def __init__(
        self,
        n_input_scalar_components: int,
        n_input_vector_components: int,
        n_output_scalar_components: int,
        n_output_vector_components: int,
        time_history: int,
        time_future: int,
        hidden_channels: int,
        activation: str = "gelu",
        norm: bool = False,
        ch_mults: Sequence[int] = (1, 2, 2, 4),
        is_attn: Sequence[bool] = (False, False, False, False),
        mid_attn: bool = False,
        n_blocks: int = 2,
        param_conditioning: Optional[str] = None,
        use_scale_shift_norm: bool = False,
        use1x1: bool = False,
        ndim: int = 2,
        padding_mode: str = "zeros",
        *,
        key,
    ):
        if activation != "gelu":
            raise NotImplementedError(f"activation {activation!r} not implemented")
        if use_scale_shift_norm:
            raise NotImplementedError(
                "use_scale_shift_norm=True (AdaGN) is not ported; the PDERefiner "
                "configuration uses the additive embedding path"
            )
        if ndim not in (1, 2, 3):
            raise NotImplementedError(f"ndim {ndim!r} not supported (1, 2, 3)")
        if padding_mode not in ("zeros", "circular"):
            raise NotImplementedError(f"padding_mode {padding_mode!r} not supported")
        if param_conditioning is not None and not param_conditioning.startswith(
            "scalar"
        ):
            raise NotImplementedError(
                f"param_conditioning {param_conditioning!r} not implemented "
                "(only 'scalar' and 'scalar_n' are supported)"
            )
        self.n_input_scalar_components = n_input_scalar_components
        self.n_input_vector_components = n_input_vector_components
        self.n_output_scalar_components = n_output_scalar_components
        self.n_output_vector_components = n_output_vector_components
        self.time_history = time_history
        self.time_future = time_future
        self.hidden_channels = hidden_channels
        self.param_conditioning = param_conditioning
        self.norm_on = norm
        self.ch_mults = tuple(ch_mults)
        self.is_attn = tuple(is_attn)
        self.mid_attn = mid_attn
        self.n_blocks = n_blocks
        self.use1x1 = use1x1
        self.ndim = ndim
        self.padding_mode = padding_mode

        n_resolutions = len(ch_mults)
        insize = time_history * (
            n_input_scalar_components + n_input_vector_components * 2
        )
        n_channels = hidden_channels
        time_embed_dim = hidden_channels * 4

        key, k_te, k_pe, k_ip = jax.random.split(key, 4)
        self.time_embed = _TimeEmbed(hidden_channels, key=k_te)
        if param_conditioning is not None:
            # upstream: pde_emb[i] per scalar parameter (oned_unet uses a
            # ModuleList; twod_unet uses a plain Sequential for the single
            # parameter -- both transfer onto this tuple)
            n_params = (
                1
                if "_" not in param_conditioning
                else int(param_conditioning.split("_")[1])
            )
            pkeys = jax.random.split(k_pe, n_params)
            self.pde_embed = tuple(_TimeEmbed(hidden_channels, key=pk) for pk in pkeys)
        else:
            self.pde_embed = None

        self.image_proj = _Conv(
            insize,
            n_channels,
            1 if use1x1 else 3,
            1,
            0 if use1x1 else 1,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k_ip,
        )

        # down
        down = []
        out_channels = in_channels = n_channels
        for i in range(n_resolutions):
            out_channels = in_channels * ch_mults[i]
            for _ in range(n_blocks):
                key, k_blk = jax.random.split(key)
                down.append(
                    _DownBlock(
                        in_channels,
                        out_channels,
                        time_embed_dim,
                        has_attn=is_attn[i],
                        norm=norm,
                        ndim=ndim,
                        padding_mode=padding_mode,
                        key=k_blk,
                    )
                )
                in_channels = out_channels
            if i < n_resolutions - 1:
                key, k_ds = jax.random.split(key)
                down.append(
                    _Downsample(
                        in_channels, ndim=ndim, padding_mode=padding_mode, key=k_ds
                    )
                )
        self.down = tuple(down)

        key, k_mid = jax.random.split(key)
        self.middle = _MiddleBlock(
            out_channels,
            time_embed_dim,
            has_attn=mid_attn,
            norm=norm,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k_mid,
        )

        # up
        up = []
        in_channels = out_channels
        for i in reversed(range(n_resolutions)):
            out_channels = in_channels
            for _ in range(n_blocks):
                key, k_blk = jax.random.split(key)
                up.append(
                    _UpBlock(
                        in_channels,
                        out_channels,
                        time_embed_dim,
                        has_attn=is_attn[i],
                        norm=norm,
                        ndim=ndim,
                        padding_mode=padding_mode,
                        key=k_blk,
                    )
                )
            out_channels = in_channels // ch_mults[i]
            key, k_blk = jax.random.split(key)
            up.append(
                _UpBlock(
                    in_channels,
                    out_channels,
                    time_embed_dim,
                    has_attn=is_attn[i],
                    norm=norm,
                    ndim=ndim,
                    padding_mode=padding_mode,
                    key=k_blk,
                )
            )
            in_channels = out_channels
            if i > 0:
                key, k_us = jax.random.split(key)
                up.append(_Upsample(in_channels, ndim=ndim, key=k_us))
        self.up = tuple(up)

        # final: GroupNorm(8, hidden_channels) -> activation -> zero-initialised conv
        self.norm = _GroupNorm(n_channels, 8) if norm else None
        out_channels = time_future * (
            n_output_scalar_components + n_output_vector_components * 2
        )
        key, k_fin = jax.random.split(key)
        self.final = _Conv(
            in_channels,
            out_channels,
            1 if use1x1 else 3,
            1,
            0 if use1x1 else 1,
            ndim=ndim,
            padding_mode=padding_mode,
            key=k_fin,
        )
        # zero_module: final conv stays at zero at init
        self.final = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            self.final,
            (jnp.zeros_like(self.final.weight), jnp.zeros_like(self.final.bias)),
        )

    def __call__(self, x: jnp.ndarray, time, z: Optional[float] = None) -> jnp.ndarray:
        """Denoise one sample: ``x (T_in, *spatial, C_in)`` -> ``(T_out, *spatial, C_out)``."""
        # collapse (T_in, C_in) into channels, upstream ordering t*C + c
        spatial = x.shape[1:-1]
        T_in, C_in = x.shape[0], x.shape[-1]
        x = jnp.moveaxis(x, 0, -2).reshape(*spatial, T_in * C_in)
        emb = self.time_embed(fourier_embedding(time, self.hidden_channels))
        if z is not None:
            if self.pde_embed is None:
                raise ValueError("z given but param_conditioning is None")
            z = jnp.asarray(z)
            zs = z.reshape(-1) if z.ndim > 0 else z[None]
            for i in range(len(self.pde_embed)):
                emb = emb + self.pde_embed[i](
                    fourier_embedding(zs[i], self.hidden_channels)
                )

        x = self.image_proj(x)

        h = [x]
        for m in self.down:
            if isinstance(m, _Downsample):
                x = m(x)
            else:
                x = m(x, emb)
            h.append(x)

        x = self.middle(x, emb)

        for m in self.up:
            if isinstance(m, _Upsample):
                x = m(x)
            else:
                s = h.pop()
                x = jnp.concatenate((x, s), axis=-1)
                x = m(x, emb)

        x = _gelu_exact(self.norm(x)) if self.norm is not None else x
        x = self.final(x)
        # split (T_out, C_out) back out
        n_out = self.n_output_scalar_components + self.n_output_vector_components * 2
        x = x.reshape(*spatial, self.time_future, n_out)
        x = jnp.moveaxis(x, -2, 0)
        return x


class CondUnet1D(CondUnet):
    """Conditioned 1-D U-Net denoiser (``ndim=1``; upstream ``oned_unet`` path)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 1)
        super().__init__(*args, **kwargs)


class CondUnet2D(CondUnet):
    """Conditioned 2-D U-Net denoiser (``ndim=2``; upstream ``twod_unet`` path)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 2)
        super().__init__(*args, **kwargs)


class CondUnet3D(CondUnet):
    """Conditioned 3-D U-Net denoiser (``ndim=3``).

    *(experimental -- no upstream oracle; naive-reference parity)*  pdearena
    has no conditioned 3-D U-Net (its ``threed.py`` is a Maxwell-ResNet);
    this variant is verified only against an independently written naive
    PyTorch reference in ``scripts/compare_pderefiner.py``.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ndim", 3)
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# deterministic refinement schedule (diffusers 0.17.1 semantics)
# ---------------------------------------------------------------------------


def _trained_betas(num_refinement_steps: int, min_noise_std: float) -> jnp.ndarray:
    """``[min_noise_std ** (k / num_refinement_steps) for k in reversed(range(n+1))]``."""
    betas = [
        min_noise_std ** (k / num_refinement_steps)
        for k in reversed(range(num_refinement_steps + 1))
    ]
    return jnp.asarray(betas, jnp.float32)


def ddpm_step(
    model_output: jnp.ndarray,
    t: int,
    sample: jnp.ndarray,
    alphas_cumprod: jnp.ndarray,
    variance_noise: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """One ``DDPMScheduler.step`` (diffusers 0.17.1, ``v_prediction``, ``clip_sample=False``).

    Returns ``prev_sample``.  The variance term (added only for ``t > 0``)
    needs a noise draw of the model-output shape; pass it explicitly for a
    deterministic loop (``None`` skips it -- caller responsibility).
    """
    prev_t = t - 1
    alpha_prod_t = alphas_cumprod[t]
    alpha_prod_t_prev = (
        alphas_cumprod[prev_t] if prev_t >= 0 else jnp.asarray(1.0, jnp.float32)
    )
    beta_prod_t = 1.0 - alpha_prod_t
    beta_prod_t_prev = 1.0 - alpha_prod_t_prev
    current_alpha_t = alpha_prod_t / alpha_prod_t_prev
    current_beta_t = 1.0 - current_alpha_t

    pred_original_sample = alpha_prod_t**0.5 * sample - beta_prod_t**0.5 * model_output
    pred_original_sample_coeff = alpha_prod_t_prev**0.5 * current_beta_t / beta_prod_t
    current_sample_coeff = current_alpha_t**0.5 * beta_prod_t_prev / beta_prod_t
    pred_prev_sample = (
        pred_original_sample_coeff * pred_original_sample
        + current_sample_coeff * sample
    )

    if t > 0:
        if variance_noise is None:
            raise ValueError(
                "ddpm_step: t>0 requires variance_noise for a deterministic step"
            )
        alpha_prod_t = alphas_cumprod[t]
        alpha_prod_t_prev = (
            alphas_cumprod[prev_t] if prev_t >= 0 else jnp.asarray(1.0, jnp.float32)
        )
        current_beta_t = 1.0 - alpha_prod_t / alpha_prod_t_prev
        variance = (1.0 - alpha_prod_t_prev) / (1.0 - alpha_prod_t) * current_beta_t
        variance = jnp.clip(variance, min=1e-20)
        pred_prev_sample = pred_prev_sample + variance**0.5 * variance_noise
    return pred_prev_sample


# ---------------------------------------------------------------------------
# the PDERefiner module (denoiser + refinement loop)
# ---------------------------------------------------------------------------


class PDERefiner(eqx.Module):
    """PDE-Refiner learned part: conditioned U-Net denoiser + refinement loop.

    Mirrors ``pdearena.models.pderefiner.PDERefiner``'s learned part:
    the denoiser is a :class:`CondUnet` (1-D/2-D/3-D) and the refinement
    loop runs the deterministic v-prediction DDPM schedule over the trained
    timesteps ``[num_refinement_steps, ..., 0]``.

    Use :meth:`denoise` for a single denoising step (the parity gate) and
    :meth:`refine` for the full multi-step rollout.
    """

    denoiser: CondUnet
    betas: Constant = eqx.field(static=True)
    alphas_cumprod: Constant = eqx.field(static=True)
    num_refinement_steps: int = eqx.field(static=True)
    min_noise_std: float = eqx.field(static=True)
    time_multiplier: float = eqx.field(static=True)

    def __init__(
        self,
        denoiser: CondUnet,
        num_refinement_steps: int = 3,
        min_noise_std: float = 4e-7,
    ):
        self.denoiser = denoiser
        self.num_refinement_steps = num_refinement_steps
        self.min_noise_std = min_noise_std
        self.time_multiplier = 1000.0 / num_refinement_steps
        betas = _trained_betas(num_refinement_steps, min_noise_std)
        self.betas = Constant(betas)
        self.alphas_cumprod = Constant(jnp.cumprod(1.0 - betas))

    @property
    def timesteps(self) -> Tuple[int, ...]:
        return tuple(range(self.num_refinement_steps, -1, -1))

    def denoise(self, x: jnp.ndarray, time, z: Optional[float] = None) -> jnp.ndarray:
        """Single denoising step: ``denoiser(x, time, z)``."""
        return self.denoiser(x, time, z)

    def __call__(self, x: jnp.ndarray, time, z: Optional[float] = None) -> jnp.ndarray:
        return self.denoise(x, time, z)

    def refine(
        self,
        x: jnp.ndarray,
        z: Optional[float],
        key,
        *,
        y0: Optional[jnp.ndarray] = None,
        variance_noise: Optional[Sequence[jnp.ndarray]] = None,
    ) -> jnp.ndarray:
        """Deterministic refinement rollout: ``x (T_in, *spatial, C_in)`` -> ``(T_out, *spatial, C_out)``.

        The rollout starts from Gaussian noise of the target shape and runs
        the trained timesteps in descending order.  ``y0`` is the initial
        noise tensor (drawn from ``key`` when ``None``).  For an exactly
        reproducible loop pass ``variance_noise`` -- one array of the model
        output shape per timestep ``t > 0`` in descending ``t`` order
        (the deterministic-noise handling used by the parity script);
        otherwise fresh noise is drawn from ``key`` at each step.
        """
        spatial = x.shape[1:-1]
        T_out = self.denoiser.time_future
        C_out = (
            self.denoiser.n_output_scalar_components
            + self.denoiser.n_output_vector_components * 2
        )
        if y0 is None:
            key, k0 = jax.random.split(key)
            y0 = jax.random.normal(k0, (T_out,) + spatial + (C_out,), dtype=x.dtype)
        y = y0
        if variance_noise is None:
            variance_noise = []
        vn_iter = iter(variance_noise)
        mult = self.time_multiplier
        for t in self.timesteps:
            x_in = jnp.concatenate((x, y), axis=0)
            pred = self.denoiser(x_in, t * mult, z)
            if t > 0:
                try:
                    vn = next(vn_iter)
                except StopIteration:
                    key, kv = jax.random.split(key)
                    vn = jax.random.normal(kv, pred.shape, dtype=pred.dtype)
                y = ddpm_step(pred, t, y, self.alphas_cumprod.value, vn)
            else:
                y = ddpm_step(pred, t, y, self.alphas_cumprod.value, None)
        return y


# ---------------------------------------------------------------------------
# user-facing factories
# ---------------------------------------------------------------------------


def pderefiner1d(
    n_input_scalar_components: int = 1,
    n_input_vector_components: int = 0,
    n_output_scalar_components: int = 1,
    n_output_vector_components: int = 0,
    time_history: int = 2,
    time_future: int = 1,
    hidden_channels: int = 64,
    activation: str = "gelu",
    norm: bool = True,
    ch_mults: Sequence[int] = (1, 2, 2, 4),
    is_attn: Sequence[bool] = (False, False, False, False),
    mid_attn: bool = False,
    n_blocks: int = 2,
    param_conditioning: Optional[str] = "scalar_2",
    use_scale_shift_norm: bool = False,
    use1x1: bool = False,
    padding_mode: str = "circular",
    num_refinement_steps: int = 3,
    min_noise_std: float = 4e-7,
    *,
    key,
) -> PDERefiner:
    """Build the 1-D PDE-Refiner learned part.

    The defaults mirror the paper's Kuramoto-Sivashinsky 1-D benchmark
    configuration: the pdearena registry entry ``Unetmod-1d-64``
    (``pdearena.modules.conditioned.oned_unet.Unet``, 64 hidden channels,
    ``norm=True``, no mid-attention, no 1x1, ``ch_mults=(1,2,2,4)``,
    ``n_blocks=2``) with the KS-1D yaml settings
    ``param_conditioning="scalar_2"`` (two PDE parameters) and
    ``padding_mode="circular"``; ``time_history`` is the *denoiser* input
    length (``args.time_history + args.time_future`` upstream, i.e. history
    plus the noised step, 2 for the KS-1D config).  The deterministic
    refinement schedule is ``num_refinement_steps=3``,
    ``min_noise_std=4e-7``, v-prediction.  Parity vs the upstream
    ``oned_unet.Unet`` oracle is verified in ``scripts/compare_pderefiner.py``.
    """
    denoiser = CondUnet1D(
        n_input_scalar_components=n_input_scalar_components,
        n_input_vector_components=n_input_vector_components,
        n_output_scalar_components=n_output_scalar_components,
        n_output_vector_components=n_output_vector_components,
        time_history=time_history,
        time_future=time_future,
        hidden_channels=hidden_channels,
        activation=activation,
        norm=norm,
        ch_mults=ch_mults,
        is_attn=is_attn,
        mid_attn=mid_attn,
        n_blocks=n_blocks,
        param_conditioning=param_conditioning,
        use_scale_shift_norm=use_scale_shift_norm,
        use1x1=use1x1,
        padding_mode=padding_mode,
        key=key,
    )
    return PDERefiner(
        denoiser, num_refinement_steps=num_refinement_steps, min_noise_std=min_noise_std
    )


def pderefiner2d(
    n_input_scalar_components: int = 1,
    n_input_vector_components: int = 0,
    n_output_scalar_components: int = 1,
    n_output_vector_components: int = 0,
    time_history: int = 2,
    time_future: int = 1,
    hidden_channels: int = 64,
    activation: str = "gelu",
    norm: bool = True,
    ch_mults: Sequence[int] = (1, 2, 2, 4),
    is_attn: Sequence[bool] = (False, False, False, False),
    mid_attn: bool = True,
    n_blocks: int = 2,
    param_conditioning: Optional[str] = "scalar",
    use_scale_shift_norm: bool = False,
    use1x1: bool = True,
    num_refinement_steps: int = 3,
    min_noise_std: float = 4e-7,
    *,
    key,
) -> PDERefiner:
    """Build the 2-D PDE-Refiner learned part (defaults match the upstream config).

    The defaults reproduce the PDERefiner denoiser configuration
    (``norm=True, mid_attn=True, use1x1=True``, 64 hidden channels,
    ``ch_mults=(1,2,2,4)``, ``n_blocks=2``, scalar parameter
    conditioning) and the deterministic refinement schedule
    (``num_refinement_steps=3``, ``min_noise_std=4e-7``, v-prediction).
    """
    denoiser = CondUnet2D(
        n_input_scalar_components=n_input_scalar_components,
        n_input_vector_components=n_input_vector_components,
        n_output_scalar_components=n_output_scalar_components,
        n_output_vector_components=n_output_vector_components,
        time_history=time_history,
        time_future=time_future,
        hidden_channels=hidden_channels,
        activation=activation,
        norm=norm,
        ch_mults=ch_mults,
        is_attn=is_attn,
        mid_attn=mid_attn,
        n_blocks=n_blocks,
        param_conditioning=param_conditioning,
        use_scale_shift_norm=use_scale_shift_norm,
        use1x1=use1x1,
        key=key,
    )
    return PDERefiner(
        denoiser, num_refinement_steps=num_refinement_steps, min_noise_std=min_noise_std
    )


def pderefiner3d(
    n_input_scalar_components: int = 1,
    n_input_vector_components: int = 0,
    n_output_scalar_components: int = 1,
    n_output_vector_components: int = 0,
    time_history: int = 2,
    time_future: int = 1,
    hidden_channels: int = 64,
    activation: str = "gelu",
    norm: bool = True,
    ch_mults: Sequence[int] = (1, 2, 2, 4),
    is_attn: Sequence[bool] = (False, False, False, False),
    mid_attn: bool = True,
    n_blocks: int = 2,
    param_conditioning: Optional[str] = "scalar",
    use_scale_shift_norm: bool = False,
    use1x1: bool = True,
    num_refinement_steps: int = 3,
    min_noise_std: float = 4e-7,
    *,
    key,
) -> PDERefiner:
    """Build the 3-D PDE-Refiner learned part.

    *(experimental -- no upstream oracle; naive-reference parity)*
    pdearena has no conditioned 3-D U-Net (its ``threed.py`` is a
    Maxwell-ResNet, a different architecture), so this 3-D variant is
    verified in ``scripts/compare_pderefiner.py`` only against an
    independently written naive PyTorch reference (the 2-D upstream code
    generalized to 3-D axes), and must be treated as experimental.  The
    defaults otherwise mirror the 2-D PDERefiner configuration
    (``norm=True, mid_attn=True, use1x1=True``, 64 hidden channels,
    ``ch_mults=(1,2,2,4)``, ``n_blocks=2``, scalar conditioning) with the
    deterministic refinement schedule.
    """
    denoiser = CondUnet3D(
        n_input_scalar_components=n_input_scalar_components,
        n_input_vector_components=n_input_vector_components,
        n_output_scalar_components=n_output_scalar_components,
        n_output_vector_components=n_output_vector_components,
        time_history=time_history,
        time_future=time_future,
        hidden_channels=hidden_channels,
        activation=activation,
        norm=norm,
        ch_mults=ch_mults,
        is_attn=is_attn,
        mid_attn=mid_attn,
        n_blocks=n_blocks,
        param_conditioning=param_conditioning,
        use_scale_shift_norm=use_scale_shift_norm,
        use1x1=use1x1,
        key=key,
    )
    return PDERefiner(
        denoiser, num_refinement_steps=num_refinement_steps, min_noise_std=min_noise_std
    )


__all__ = [
    "PDERefiner",
    "CondUnet",
    "CondUnet1D",
    "CondUnet2D",
    "CondUnet3D",
    "CondResidualBlock",
    "AttentionBlock",
    "fourier_embedding",
    "ddpm_step",
    "pderefiner1d",
    "pderefiner2d",
    "pderefiner3d",
    "_trained_betas",
]

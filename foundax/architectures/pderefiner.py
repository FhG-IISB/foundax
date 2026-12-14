"""PDERefiner -- conditioned 2-D U-Net denoiser + deterministic refinement loop.

**Paper:** Lippe, Veeling, Perdikaris, Putzky, Welling, *"PDE-Refiner:
Achieving Accurate Long Rollouts Using Neural PDE Solvers"* (NeurIPS
2023). https://arxiv.org/abs/2308.05732

This module ports the *learned part* of PDE-Refiner to Equinox: the
conditioned 2-D U-Net denoiser and the deterministic DDPMScheduler
refinement loop it is trained and sampled with.  The reference is the
PyTorch implementation in the Microsoft ``pdearena`` repository (pinned
commit ``78a8b03``, https://github.com/microsoft/pdearena, **MIT**),
specifically:

* the conditioned denoiser ``pdearena.modules.conditioned.twod_unet.Unet``
  with ``norm=True, mid_attn=True, use1x1=True`` and
  ``param_conditioning="scalar"`` (the PDERefiner registry entry
  ``Unetmodattn-64-1x1``-style configuration, which is what
  ``pdearena.models.pderefiner.PDERefiner`` instantiates through
  ``COND_MODEL_REGISTRY`` and calls as ``model(x_in, time=k*mult, z=cond)``);
* the deterministic refinement schedule from
  ``pdearena/models/pderefiner.py``: trained betas
  ``min_noise_std ** (k / num_refinement_steps)`` (``min_noise_std=4e-7``,
  ``num_refinement_steps=3``), ``num_train_timesteps=4``,
  ``prediction_type="v_prediction"``, ``clip_sample=False`` (diffusers
  0.17.1 semantics), refinement timesteps ``[3, 2, 1, 0]`` and the time
  multiplier ``1000 / num_refinement_steps``.

Numerical parity against the upstream PyTorch model (tensor-by-tensor
weight transfer, identical input) is verified by
``scripts/compare_pderefiner.py``; this module is an independent
re-implementation and never copies upstream source.

Conventions (foundax): one unbatched channel-last sample.  The denoiser
input is ``x`` of shape ``(T_in, H, W, C_in)`` (time-leading,
channel-last); ``time`` is the *already scaled* diffusion time
(``k * 1000/num_refinement_steps``, a scalar) and ``z`` the scalar PDE
parameter (or ``None``).  The output is ``(T_out, H, W, C_out)`` with
``T_out = time_future``.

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
    from foundax.architectures.pderefiner import pderefiner2d

    model = pderefiner2d(key=jax.random.PRNGKey(0))
    z = 0.001                                                    # viscosity
    # one denoising step at diffusion time t=2 (scaled); x is the full model
    # input (time_history steps, i.e. history + noised future concatenated):
    x_in = jax.random.normal(jax.random.PRNGKey(1), (2, 16, 16, 1))
    pred = model.denoise(x_in, time=2 * model.time_multiplier, z=z)  # (1, 16, 16, 1)
    # full deterministic refinement (3 steps) from the history only
    # (time_history - time_future steps); noise is drawn from the key:
    x_hist = jax.random.normal(jax.random.PRNGKey(2), (1, 16, 16, 1))
    y = model.refine(x_hist, z, key=jax.random.PRNGKey(3))         # (1, 16, 16, 1)
"""

from __future__ import annotations

import functools
from typing import Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp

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


class _Conv2d(eqx.Module):
    """2-D convolution on NHWC data with explicit integer padding (torch-style).

    Weight layout ``(kH, kW, in, out)`` matches the foundax convention
    (and the ``scripts/_pt2eqx.py`` copiers); the padding is applied as
    ``pad`` zeros on both sides of each spatial axis, exactly like
    ``torch.nn.Conv2d(..., padding=pad)`` (jax ``"SAME"`` would pad
    asymmetrically for stride 2).
    """

    weight: jnp.ndarray  # (kH, kW, in, out)
    bias: Optional[jnp.ndarray]
    kernel: Tuple[int, int] = eqx.field(static=True)
    strides: Tuple[int, int] = eqx.field(static=True)
    pad: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = (3, 3),
        strides: Tuple[int, int] = (1, 1),
        pad: int = 0,
        use_bias: bool = True,
        *,
        key,
    ):
        kh = kw = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        if not isinstance(kernel_size, int):
            kw = kernel_size[1]
        self.kernel = (kh, kw)
        self.strides = strides
        self.pad = pad
        fan_in = in_channels * kh * kw
        std = 1.0 / jnp.sqrt(jnp.asarray(fan_in, jnp.float32))
        wkey, bkey = jax.random.split(key)
        self.weight = jax.random.normal(wkey, (kh, kw, in_channels, out_channels)) * std
        self.bias = jnp.zeros(out_channels) if use_bias else None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        was_unbatched = x.ndim == 3
        if was_unbatched:
            x = x[None]
        p = self.pad
        padding = ((p, p), (p, p))
        y = jax.lax.conv_general_dilated(
            x,
            self.weight,
            self.strides,
            padding,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        if self.bias is not None:
            y = y + self.bias
        if was_unbatched:
            y = y[0]
        return y


class _ConvTranspose2d(eqx.Module):
    """2-D transposed convolution, ``torch.nn.ConvTranspose2d(k, k, s, s, p, p)``.

    Implemented as zero-interleave + pad + unit-stride correlation with the
    spatially flipped kernel -- numerically identical to PyTorch's
    ``ConvTranspose2d`` (verified to float32 noise; jax's native
    ``conv_transpose`` pads asymmetrically and does not match).  Weight
    layout ``(kH, kW, in, out)`` mirrors the torch state dict transposed.
    """

    weight: jnp.ndarray  # (kH, kW, in, out)
    bias: Optional[jnp.ndarray]
    kernel: Tuple[int, int] = eqx.field(static=True)
    strides: Tuple[int, int] = eqx.field(static=True)
    pad: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = (4, 4),
        strides: Tuple[int, int] = (2, 2),
        pad: int = 1,
        use_bias: bool = True,
        *,
        key,
    ):
        kh = kw = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        if not isinstance(kernel_size, int):
            kw = kernel_size[1]
        self.kernel = (kh, kw)
        self.strides = strides
        self.pad = pad
        fan_in = in_channels * kh * kw
        std = 1.0 / jnp.sqrt(jnp.asarray(fan_in, jnp.float32))
        wkey, bkey = jax.random.split(key)
        self.weight = jax.random.normal(wkey, (kh, kw, in_channels, out_channels)) * std
        self.bias = jnp.zeros(out_channels) if use_bias else None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        was_unbatched = x.ndim == 3
        if was_unbatched:
            x = x[None]
        kh, kw = self.kernel
        s1, s2 = self.strides
        p = self.pad
        B, H, W, C = x.shape
        # zero-interleave: x lands on even indices of a (H*s - 1, W*s - 1) grid
        xup = jnp.zeros((B, H * s1 - 1, W * s2 - 1, C))
        xup = xup.at[:, 0 : H * s1 : s1, 0 : W * s2 : s2].set(x)
        # pad (k - 1 - p) zeros on each side
        pad_lo = kh - 1 - p
        pad_hi = kw - 1 - p
        xp = jnp.pad(xup, ((0, 0), (pad_lo, pad_lo), (pad_hi, pad_hi), (0, 0)))
        # unit-stride correlation with the flipped kernel (flip kH, kW axes)
        w = self.weight[::-1, ::-1]
        y = jax.lax.conv_general_dilated(
            xp, w, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        if self.bias is not None:
            y = y + self.bias
        if was_unbatched:
            y = y[0]
        return y


class _GroupNorm(eqx.Module):
    """GroupNorm over the grid and channel groups of one channel-last sample.

    Matches ``torch.nn.GroupNorm(groups, channels, eps=1e-5)`` applied to an
    NHWC tensor (per-sample statistics, per-channel affine).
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
        was_unbatched = x.ndim == 3
        if was_unbatched:
            x = x[None]
        g = self.groups
        c = x.shape[-1]
        y = x.reshape(x.shape[:-1] + (g, c // g))
        axes = tuple(range(x.ndim - 1)) + (-1,)
        mean = jnp.mean(y, axis=axes, keepdims=True)
        var = jnp.var(y, axis=axes, keepdims=True)
        y = (y - mean) * jax.lax.rsqrt(var + self.eps)
        y = y.reshape(x.shape)
        y = y * self.weight + self.bias
        if was_unbatched:
            y = y[0]
        return y


# ---------------------------------------------------------------------------
# conditioned U-Net blocks (upstream pdearena.modules.conditioned.twod_unet)
# ---------------------------------------------------------------------------


class CondResidualBlock(eqx.Module):
    """Wide residual block with conditioning (``ResidualBlock`` upstream).

    ``conv1`` is a 3x3 convolution, ``conv2`` a *zero-initialised* 3x3
    convolution (upstream ``zero_module``), with the conditioning embedding
    added to the first branch (``use_scale_shift_norm=False`` path -- the
    configuration used by PDERefiner).  GroupNorm with ``groups=1`` is
    applied when ``norm=True``.
    """

    conv1: _Conv2d
    conv2: _Conv2d
    shortcut: Optional[_Conv2d]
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
        *,
        key,
    ):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        self.conv1 = _Conv2d(in_channels, out_channels, (3, 3), (1, 1), 1, key=k1)
        self.conv2 = _Conv2d(out_channels, out_channels, (3, 3), (1, 1), 1, key=k2)
        # zero_module: conv2 stays at zero at init (matches upstream)
        self.conv2 = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            self.conv2,
            (jnp.zeros_like(self.conv2.weight), jnp.zeros_like(self.conv2.bias)),
        )
        if in_channels != out_channels:
            self.shortcut = _Conv2d(
                in_channels, out_channels, (1, 1), (1, 1), 0, key=k3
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
    """Spatial self-attention (``AttentionBlock`` upstream, 1 head).

    .. note::

        The upstream block *constructs* a ``GroupNorm`` (``self.norm``)
        but never applies it in ``forward``; we faithfully reproduce the
        forward math (GroupNorm-less) and omit the dead parameters.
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
        was_unbatched = x.ndim == 3
        if was_unbatched:
            x = x[None]
        B, H, W, C = x.shape
        tok = x.reshape(B, H * W, C)
        qkv = self.projection(tok).reshape(B, H * W, self.n_heads, 3 * self.d_k)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        attn = jnp.einsum("bihd,bjhd->bijh", q, k) * self.scale
        attn = jax.nn.softmax(attn, axis=1)
        res = jnp.einsum("bijh,bjhd->bihd", attn, v)
        res = res.reshape(B, H * W, self.n_heads * self.d_k)
        res = self.output(res)
        res = res + tok
        res = res.reshape(B, H, W, C)
        if was_unbatched:
            res = res[0]
        return res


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
        *,
        key,
    ):
        k1, k2 = jax.random.split(key)
        self.res = CondResidualBlock(
            in_channels, out_channels, cond_channels, norm=norm, key=k1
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
        *,
        key,
    ):
        k1, k2 = jax.random.split(key)
        self.res = CondResidualBlock(
            in_channels + out_channels, out_channels, cond_channels, norm=norm, key=k1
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

    def __init__(self, n_channels, cond_channels, has_attn=False, norm=False, *, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.res1 = CondResidualBlock(
            n_channels, n_channels, cond_channels, norm=norm, key=k1
        )
        self.attn = AttentionBlock(n_channels, key=k2) if has_attn else None
        self.res2 = CondResidualBlock(
            n_channels, n_channels, cond_channels, norm=norm, key=k3
        )

    def __call__(self, x, emb):
        x = self.res1(x, emb)
        if self.attn is not None:
            x = self.attn(x)
        x = self.res2(x, emb)
        return x


class _Downsample(eqx.Module):
    """3x3 stride-2 convolution, padding 1 (upstream ``Downsample``)."""

    conv: _Conv2d

    def __init__(self, n_channels, *, key):
        self.conv = _Conv2d(n_channels, n_channels, (3, 3), (2, 2), 1, key=key)

    def __call__(self, x):
        return self.conv(x)


class _Upsample(eqx.Module):
    """4x4 stride-2 transposed convolution, padding 1 (upstream ``Upsample``)."""

    conv: _ConvTranspose2d

    def __init__(self, n_channels, *, key):
        self.conv = _ConvTranspose2d(n_channels, n_channels, (4, 4), (2, 2), 1, key=key)

    def __call__(self, x):
        return self.conv(x)


# ---------------------------------------------------------------------------
# the conditioned 2-D U-Net denoiser
# ---------------------------------------------------------------------------


class CondUnet2D(eqx.Module):
    """Conditioned 2-D U-Net denoiser (upstream ``...conditioned.twod_unet.Unet``).

    One unbatched channel-last sample: input ``x`` of shape
    ``(T_in, H, W, C_in)``, scalar diffusion time ``time`` (already scaled
    by the caller) and optional scalar PDE parameter ``z``; output
    ``(T_out, H, W, C_out)``.
    """

    time_embed: _TimeEmbed
    pde_embed: Optional[_TimeEmbed]
    image_proj: _Conv2d
    down: Tuple[Union[_DownBlock, _Downsample], ...]
    middle: _MiddleBlock
    up: Tuple[Union[_UpBlock, _Upsample], ...]
    norm: Optional[_GroupNorm]
    final: _Conv2d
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

        n_resolutions = len(ch_mults)
        insize = time_history * (
            n_input_scalar_components + n_input_vector_components * 2
        )
        n_channels = hidden_channels
        time_embed_dim = hidden_channels * 4

        key, k_te, k_pe, k_ip = jax.random.split(key, 4)
        self.time_embed = _TimeEmbed(hidden_channels, key=k_te)
        if param_conditioning is not None:
            if param_conditioning != "scalar":
                raise NotImplementedError(
                    f"param_conditioning {param_conditioning!r} not implemented"
                )
            self.pde_embed = _TimeEmbed(hidden_channels, key=k_pe)
        else:
            self.pde_embed = None

        self.image_proj = _Conv2d(
            insize,
            n_channels,
            (1, 1) if use1x1 else (3, 3),
            (1, 1),
            1 if not use1x1 else 0,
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
                        key=k_blk,
                    )
                )
                in_channels = out_channels
            if i < n_resolutions - 1:
                key, k_ds = jax.random.split(key)
                down.append(_Downsample(in_channels, key=k_ds))
        self.down = tuple(down)

        key, k_mid = jax.random.split(key)
        self.middle = _MiddleBlock(
            out_channels, time_embed_dim, has_attn=mid_attn, norm=norm, key=k_mid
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
                    key=k_blk,
                )
            )
            in_channels = out_channels
            if i > 0:
                key, k_us = jax.random.split(key)
                up.append(_Upsample(in_channels, key=k_us))
        self.up = tuple(up)

        # final: GroupNorm(8, hidden_channels) -> activation -> zero-initialised conv
        self.norm = _GroupNorm(n_channels, 8) if norm else None
        out_channels = time_future * (
            n_output_scalar_components + n_output_vector_components * 2
        )
        key, k_fin = jax.random.split(key)
        self.final = _Conv2d(
            in_channels,
            out_channels,
            (1, 1) if use1x1 else (3, 3),
            (1, 1),
            0 if use1x1 else 1,
            key=k_fin,
        )
        # zero_module: final conv stays at zero at init
        self.final = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            self.final,
            (jnp.zeros_like(self.final.weight), jnp.zeros_like(self.final.bias)),
        )

    def __call__(self, x: jnp.ndarray, time, z: Optional[float] = None) -> jnp.ndarray:
        """Denoise one sample: ``x (T_in, H, W, C_in)`` -> ``(T_out, H, W, C_out)``."""
        # collapse (T_in, C_in) into channels, upstream ordering t*C + c
        T_in, H, W, C_in = x.shape
        x = jnp.moveaxis(x, 0, -2).reshape(H, W, T_in * C_in)
        emb = self.time_embed(fourier_embedding(time, self.hidden_channels))
        if z is not None:
            if self.pde_embed is None:
                raise ValueError("z given but param_conditioning is None")
            emb = emb + self.pde_embed(fourier_embedding(z, self.hidden_channels))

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
        x = x.reshape(x.shape[0], x.shape[1], self.time_future, n_out)
        x = jnp.moveaxis(x, -2, 0)
        return x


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
    the denoiser is ``CondUnet2D`` and the refinement loop runs the
    deterministic v-prediction DDPM schedule over the trained timesteps
    ``[num_refinement_steps, ..., 0]``.

    Use :meth:`denoise` for a single denoising step (the parity gate) and
    :meth:`refine` for the full multi-step rollout.
    """

    denoiser: CondUnet2D
    betas: jnp.ndarray
    alphas_cumprod: jnp.ndarray
    num_refinement_steps: int = eqx.field(static=True)
    min_noise_std: float = eqx.field(static=True)
    time_multiplier: float = eqx.field(static=True)

    def __init__(
        self,
        denoiser: CondUnet2D,
        num_refinement_steps: int = 3,
        min_noise_std: float = 4e-7,
    ):
        self.denoiser = denoiser
        self.num_refinement_steps = num_refinement_steps
        self.min_noise_std = min_noise_std
        self.time_multiplier = 1000.0 / num_refinement_steps
        self.betas = _trained_betas(num_refinement_steps, min_noise_std)
        self.alphas_cumprod = jnp.cumprod(1.0 - self.betas)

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
        """Deterministic refinement rollout: ``x (T_in, H, W, C_in)`` -> ``(T_out, H, W, C_out)``.

        The rollout starts from Gaussian noise of the target shape and runs
        the trained timesteps in descending order.  ``y0`` is the initial
        noise tensor (drawn from ``key`` when ``None``).  For an exactly
        reproducible loop pass ``variance_noise`` -- one array of the model
        output shape per timestep ``t > 0`` in descending ``t`` order
        (the deterministic-noise handling used by the parity script);
        otherwise fresh noise is drawn from ``key`` at each step.
        """
        H, W = x.shape[1], x.shape[2]
        T_out = self.denoiser.time_future
        C_out = (
            self.denoiser.n_output_scalar_components
            + self.denoiser.n_output_vector_components * 2
        )
        if y0 is None:
            key, k0 = jax.random.split(key)
            y0 = jax.random.normal(k0, (T_out, H, W, C_out), dtype=x.dtype)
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
                y = ddpm_step(pred, t, y, self.alphas_cumprod, vn)
            else:
                y = ddpm_step(pred, t, y, self.alphas_cumprod, None)
        return y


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
    """Build the PDE-Refiner learned part (defaults match the upstream config).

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


__all__ = [
    "PDERefiner",
    "CondUnet2D",
    "CondResidualBlock",
    "AttentionBlock",
    "fourier_embedding",
    "ddpm_step",
    "pderefiner2d",
    "_trained_betas",
]

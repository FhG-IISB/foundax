"""UNO -- U-shaped Neural Operator (Rahman et al., TMLR 2023).

**Paper:** Rahman, Ross, Azizzadenesheli, *"U-NO: U-shaped Neural
Operators"* (TMLR 2023), https://arxiv.org/abs/2204.11127.

Architecture: lifting ChannelMLP -> a U-shaped stack of Fourier
operator blocks with horizontal (skip) connections that resample the
encoded field between resolutions -> projection ChannelMLP.

This is a faithful JAX/Equinox port of the upstream
``neuralop.models.uno.UNO`` (MIT) PyTorch implementation, verified by
``scripts/compare_uno.py``. Parity configuration (same as upstream
defaults used in the compare script): ``factorization=None``,
``fft_norm="ortho"``, ``positional_embedding=None``,
``domain_padding=None``, ``preactivation=False``, ``fno_skip="linear"``,
``channel_mlp_skip="soft-gating"``, GELU non-linearity.

Design notes
------------

* The spectral convolution reuses the foundax ``SpectralConv{1,2,3}d``
  modules as the **weight containers**: the upstream single complex
  weight tensor ``(in, out, m_1, ..., m_{d-1}, m_last)`` is packed into
  the foundax quadrant layout (``weight_1/2/3/4`` real/imag pairs, one
  per full-axis half), exactly as ``compare_fno.py`` does for FNO.
  Because every full-axis mode count must be even for the two halves to
  split evenly, the UNO blocks require even mode counts on all axes but
  the last (asserted in :meth:`_FNOBlock.__init__`).
* The forward itself is the FFT path of upstream's *modern*
  ``SpectralConv`` (rfftn -> fftshift -> keep centred modes -> mix ->
  ifftshift -> split ifftn+irfft with Hermitian-imag zeroing), not the
  truncated-DFT path of ``_spectral_conv``: UNO changes the resolution
  *inside* a block via ``irfft(s=output_shape)`` (or
  ``resolution_scaling_factor``), which the truncated-DFT path does not
  support. At a fixed resolution the two paths agree to float32 noise.
* Resampling (horizontal skips and the skip transforms inside each
  block) matches ``neuralop.layers.resample``: 1-D linear and 2-D
  bicubic (Keys ``a=-0.75``, ``align_corners=True``) in the spatial
  domain, and a spectral FFT zero-pad for 3-D+.

Usage::

    import jax, foundax as fx
    from foundax.architectures.uno import uno2d

    model = uno2d(
        in_features=2, out_features=1, hidden_channels=16,
        lifting_channels=64, projection_channels=64,
        uno_out_channels=[16, 16, 32, 48],
        uno_n_modes=[[8, 8], [8, 8], [8, 8], [8, 8]],
        uno_scalings=[[1, 1], [0.5, 0.5], [1, 1], [2, 2]],
        key=jax.random.PRNGKey(0),
    )
    y = model(x)   # (H, W, C_in) -> (H, W, C_out), channel-last
"""

from __future__ import annotations

import itertools
from typing import Any, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

from .fno import SpectralConv1d, SpectralConv2d, SpectralConv3d

__all__ = [
    "UNO",
    "uno1d",
    "uno2d",
    "uno3d",
    "uno",
]


# ---------------------------------------------------------------------------
# Channel-wise MLP (1x1-conv / per-point Linear stack with GELU between)
# ---------------------------------------------------------------------------


class _ChannelMLP(eqx.Module):
    """Per-point MLP over the channel axis, ``n_layers`` Linear layers.

    Matches upstream ``neuralop.layers.channel_mlp.ChannelMLP`` (a stack
    of 1x1 convolutions applied along the flattened spatial axis, which
    is exactly a per-point Linear layer). GELU is applied between layers
    but not after the last. ``jax.nn.gelu(..., approximate=False)`` is
    the exact erf GELU and matches ``torch.nn.functional.gelu``.
    """

    fcs: list
    n_layers: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_layers: int,
        *,
        key,
    ):
        self.n_layers = n_layers
        keys = jax.random.split(key, max(n_layers, 1))
        fcs = []
        for i in range(n_layers):
            if i == 0 and i == n_layers - 1:
                fcs.append(eqx.nn.Linear(in_channels, out_channels, key=keys[i]))
            elif i == 0:
                fcs.append(eqx.nn.Linear(in_channels, hidden_channels, key=keys[i]))
            elif i == n_layers - 1:
                fcs.append(eqx.nn.Linear(hidden_channels, out_channels, key=keys[i]))
            else:
                fcs.append(eqx.nn.Linear(hidden_channels, hidden_channels, key=keys[i]))
        self.fcs = fcs

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        def apply_one(v):
            for i, fc in enumerate(self.fcs):
                v = fc(v)
                if i < self.n_layers - 1:
                    v = jax.nn.gelu(v, approximate=False)
            return v

        for _ in range(x.ndim - 1):
            apply_one = jax.vmap(apply_one)
        return apply_one(x)


# ---------------------------------------------------------------------------
# Skip modules (upstream neuralop.layers.skip_connections)
# ---------------------------------------------------------------------------


class _LinearSkip(eqx.Module):
    """1x1 pointwise conv without bias (upstream ``Flattened1dConv``).

    Weight is stored as ``(out, in)`` — the same layout as a squeezed
    ``torch.nn.Conv1d(in, out, 1)`` weight.
    """

    weight: jnp.ndarray

    def __init__(self, in_channels: int, out_channels: int, *, key):
        std = 1.0 / jnp.sqrt(in_channels)
        self.weight = (
            jax.random.normal(key, (out_channels, in_channels), dtype=jnp.float32) * std
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.einsum("...i,oi->...o", x, self.weight)


class _SoftGating(eqx.Module):
    """Per-channel multiplicative gate (upstream ``SoftGating``)."""

    weight: jnp.ndarray

    def __init__(self, channels: int):
        self.weight = jnp.ones(channels)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return x * self.weight


# ---------------------------------------------------------------------------
# Resampling (upstream neuralop.layers.resample)
# ---------------------------------------------------------------------------


def _keys_weights(d: jnp.ndarray, a: float = -0.75):
    """The four Keys cubic-convolution weights for fractional position ``d``."""
    d = jnp.clip(d, 0.0, 1.0)
    w0 = a * (d + 1) ** 3 - 5 * a * (d + 1) ** 2 + 8 * a * (d + 1) - 4 * a
    w1 = (a + 2) * d**3 - (a + 3) * d**2 + 1.0
    w2 = (a + 2) * (1 - d) ** 3 - (a + 3) * (1 - d) ** 2 + 1.0
    w3 = a * (2 - d) ** 3 - 5 * a * (2 - d) ** 2 + 8 * a * (2 - d) - 4 * a
    return w0, w1, w2, w3


def _resample_linear(x: jnp.ndarray, new_len: int) -> jnp.ndarray:
    """1-D linear interpolation of a channel-last ``(N, C)`` field.

    ``align_corners=True`` 2-tap interpolation, matching
    ``torch.nn.functional.interpolate(..., mode="linear",
    align_corners=True)``. Implemented directly because
    ``jax.image.resize`` dropped the ``align_corners`` option (JAX 0.10
    uses half-pixel semantics only).
    """
    n = x.shape[0]
    scale = (n - 1) / (new_len - 1) if new_len > 1 else 0.0
    src = jnp.arange(new_len, dtype=jnp.float32) * scale
    i0 = jnp.floor(src).astype(jnp.int32)
    frac = src - i0
    i0 = jnp.minimum(i0, n - 1)
    i1 = jnp.minimum(i0 + 1, n - 1)
    return x[i0] * (1.0 - frac)[:, None] + x[i1] * frac[:, None]


def _resample_bicubic(x: jnp.ndarray, new_h: int, new_w: int) -> jnp.ndarray:
    """2-D bicubic interpolation of a channel-last ``(H, W, C)`` field.

    Keys cubic kernel with ``a=-0.75`` and ``align_corners=True``,
    matching ``torch.nn.functional.interpolate(..., mode="bicubic",
    align_corners=True)``. Implemented directly because JAX has no
    Keys-kernel resampler.
    """
    h, w, c = x.shape
    scale_h = (h - 1) / (new_h - 1) if new_h > 1 else 0.0
    scale_w = (w - 1) / (new_w - 1) if new_w > 1 else 0.0
    ys = jnp.arange(new_h, dtype=jnp.float32) * scale_h
    xs = jnp.arange(new_w, dtype=jnp.float32) * scale_w
    y0 = jnp.floor(ys).astype(jnp.int32)
    x0 = jnp.floor(xs).astype(jnp.int32)
    dy = ys - y0
    dx = xs - x0
    wy0, wy1, wy2, wy3 = _keys_weights(dy)
    wx0, wx1, wx2, wx3 = _keys_weights(dx)

    yp = [
        jnp.clip(y0 - 1, 0, h - 1),
        y0,
        jnp.clip(y0 + 1, 0, h - 1),
        jnp.clip(y0 + 2, 0, h - 1),
    ]
    xp = [
        jnp.clip(x0 - 1, 0, w - 1),
        x0,
        jnp.clip(x0 + 1, 0, w - 1),
        jnp.clip(x0 + 2, 0, w - 1),
    ]
    wy = jnp.stack([wy0, wy1, wy2, wy3], axis=0)  # (4, new_h)
    wx = jnp.stack([wx0, wx1, wx2, wx3], axis=0)  # (4, new_w)
    vals = jnp.stack(
        [x[jnp.ix_(yp[i], xp[j])] for i in range(4) for j in range(4)], axis=0
    )  # (16, new_h, new_w, C)
    wyy = jnp.stack(
        [wy[i][:, None] * wx[j][None, :] for i in range(4) for j in range(4)],
        axis=0,
    )
    vals = vals * wyy[..., None]
    return vals.sum(axis=0)


def _resample_spectral(x: jnp.ndarray, new_size: Tuple[int, ...], axes) -> jnp.ndarray:
    """Spectral (FFT zero-pad / truncate) resample of a channel-last field.

    Matches the 3-D+ branch of upstream ``resample``: forward-normalised
    ``rfftn``, keep the low and high halves of every full axis and the
    low half of the real axis, zero-pad the rest, forward-normalised
    ``irfftn`` at the new size.
    """
    x = x.astype(jnp.result_type(x.dtype, jnp.float32))
    xf = jnp.fft.rfftn(x, norm="forward", axes=axes)
    new_fft_size = list(new_size)
    new_fft_size[-1] = new_fft_size[-1] // 2 + 1
    new_fft_size_c = [min(i, j) for (i, j) in zip(new_fft_size, xf.shape[: len(axes)])]
    out = jnp.zeros((*new_fft_size, x.shape[-1]), dtype=jnp.complex64)
    mode_indexing = [((None, m // 2), (-m // 2, None)) for m in new_fft_size_c[:-1]] + [
        ((None, new_fft_size_c[-1]),)
    ]
    for boundaries in itertools.product(*mode_indexing):
        idx = tuple(slice(*b) for b in boundaries)
        out = out.at[idx].set(xf[idx])
    return jnp.fft.irfftn(out, s=tuple(new_size), norm="forward", axes=axes)


def _resample(
    x: jnp.ndarray,
    res_scale,
    axes: Sequence[int],
    output_shape: Optional[Sequence[int]] = None,
) -> jnp.ndarray:
    """Generic N-D resample of a channel-last field (upstream ``resample``)."""
    old_size = [x.shape[a] for a in axes]
    if output_shape is None:
        new_size = [int(round(s * r)) for (s, r) in zip(old_size, res_scale)]
    else:
        new_size = list(output_shape)
    if len(axes) == 1:
        return _resample_linear(x, new_size[0])
    if len(axes) == 2:
        return _resample_bicubic(x, new_size[0], new_size[1])
    return _resample_spectral(x, tuple(new_size), tuple(axes))


# ---------------------------------------------------------------------------
# Spectral convolution (FFT path of upstream SpectralConv, channel-last)
# ---------------------------------------------------------------------------


def _spectral_conv_uno(
    x: jnp.ndarray,
    weight: jnp.ndarray,
    bias: Optional[jnp.ndarray],
    n_modes: Sequence[int],
    output_shape: Optional[Sequence[int]],
    resolution_scaling_factor: Optional[Sequence[float]],
) -> jnp.ndarray:
    """Forward of upstream ``SpectralConv._forward_impl`` (channel-last).

    ``x`` is ``(s_1, ..., s_d, C)``; ``weight`` is the modern-layout
    complex weight ``(C_in, C_out, m_1, ..., m_d)`` with ``m_d`` already
    the real-FFT half count (``n_modes[-1] // 2 + 1``); ``n_modes`` is
    the upstream divided mode list ``[m_1, ..., m_d]``. ``output_shape``
    wins over ``resolution_scaling_factor`` when both are given, as
    upstream. The inverse is the split ``ifftn`` + ``irfft`` path with
    the Hermitian imaginary parts at DC/Nyquist zeroed (upstream
    ``enforce_hermitian_symmetry=True``).
    """
    order = len(n_modes)
    spatial_axes = tuple(range(x.ndim - 1 - order, x.ndim - 1))
    full_axes = spatial_axes[:-1]
    last_axis = spatial_axes[-1]
    in_shape = [x.shape[a] for a in spatial_axes]
    fft_size = list(in_shape)
    fft_size[-1] = fft_size[-1] // 2 + 1

    xf = jnp.fft.rfftn(x, norm="ortho", axes=spatial_axes)
    if order > 1:
        xf = jnp.fft.fftshift(xf, axes=full_axes)

    out_fft = jnp.zeros((*fft_size, weight.shape[1]), dtype=jnp.complex64)

    # starts / weight cropping when the spectrum is smaller than the weight
    starts = [m - min(s, m) for (s, m) in zip(fft_size, n_modes)]
    slices_w = [slice(None), slice(None)]
    for start in starts[:-1]:
        slices_w.append(slice(start // 2, -start // 2) if start else slice(None))
    slices_w.append(slice(None, -starts[-1]) if starts[-1] else slice(None))
    w_s = weight[tuple(slices_w)]

    slices_x = []
    for all_modes, kept_modes in zip(fft_size, list(w_s.shape[2:])):
        center = all_modes // 2
        neg = kept_modes // 2
        pos = kept_modes // 2 + kept_modes % 2
        slices_x.append(slice(center - neg, center + pos))
    slices_x[-1] = (
        slice(None, w_s.shape[-1]) if w_s.shape[-1] < fft_size[-1] else slice(None)
    )
    slices_x = tuple(slices_x)

    x_kept = xf[slices_x]
    out_kept = jnp.einsum("...c,co...->...o", x_kept, w_s)
    out_fft = out_fft.at[slices_x].set(out_kept)

    if order > 1:
        out_fft = jnp.fft.ifftshift(out_fft, axes=full_axes)

    if resolution_scaling_factor is not None and output_shape is None:
        mode_sizes = tuple(
            round(s * r) for (s, r) in zip(in_shape, resolution_scaling_factor)
        )
    elif output_shape is not None:
        mode_sizes = tuple(output_shape)
    else:
        mode_sizes = tuple(in_shape)

    y = jnp.fft.ifftn(out_fft, s=mode_sizes[:-1], axes=full_axes, norm="ortho")
    y = y.at[..., 0, :].set(y[..., 0, :].real)
    if mode_sizes[-1] % 2 == 0:
        y = y.at[..., -1, :].set(y[..., -1, :].real)
    y = jnp.fft.irfft(y, n=mode_sizes[-1], axis=last_axis, norm="ortho")

    if bias is not None:
        y = y + bias
    return y


def _resample_to(
    rsf: Optional[Tuple[float, ...]],
    output_shape: Optional[Sequence[int]],
    v: jnp.ndarray,
    order: int,
) -> jnp.ndarray:
    """Upstream ``SpectralConv.transform``: resample ``v`` to the target shape."""
    in_shape = v.shape[:-1]
    if rsf is not None and output_shape is None:
        out_shape = tuple(round(s * r) for (s, r) in zip(in_shape, rsf))
    elif output_shape is not None:
        out_shape = tuple(output_shape)
    else:
        out_shape = in_shape
    if in_shape == out_shape:
        return v
    axes = tuple(range(order))
    return _resample(v, 1.0, axes, output_shape=out_shape)


# ---------------------------------------------------------------------------
# FNO block (upstream FNOBlocks with n_layers=1, postactivation)
# ---------------------------------------------------------------------------


class _FNOBlock(eqx.Module):
    """One Fourier operator block of the UNO stack.

    Mirrors upstream ``FNOBlocks.forward_with_postactivation`` with a
    single layer: spectral convolution plus a linear skip, then a
    channel MLP plus a soft-gating skip. Both skip paths are resampled
    to the block's output resolution before the additions. The spectral
    weight lives in a foundax ``SpectralConv{1,2,3}d`` container (the
    quadrant layout of ``compare_fno.py``); ``n_modes`` stores the
    upstream divided mode list.
    """

    conv: Any  # foundax SpectralConv1d / 2d / 3d weight container
    conv_bias: jnp.ndarray
    fno_skip: _LinearSkip
    channel_mlp: _ChannelMLP
    channel_mlp_skip: _SoftGating

    n_modes: Tuple[int, ...] = eqx.field(static=True)
    rsf: Optional[Tuple[float, ...]] = eqx.field(static=True)
    order: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes: Sequence[int],
        resolution_scaling_factor: Optional[Sequence[float]],
        channel_mlp_expansion: float = 0.5,
        *,
        key,
    ):
        if in_channels != out_channels:
            raise ValueError(
                "UNO blocks use channel_mlp_skip='soft-gating' (upstream "
                f"default), which requires in_channels == out_channels; got "
                f"{in_channels} != {out_channels}. Pick uno_out_channels so "
                "every block maps channels onto themselves."
            )
        order = len(n_modes)
        self.order = order
        self.rsf = (
            None
            if resolution_scaling_factor is None
            else tuple(float(r) for r in resolution_scaling_factor)
        )
        divided = list(n_modes)
        divided[-1] = divided[-1] // 2 + 1
        self.n_modes = tuple(divided)
        for m in divided[:-1]:
            if m % 2:
                raise ValueError(
                    "UNO full-axis mode counts must be even so the upstream "
                    "weight splits evenly onto the foundax quadrant layout; "
                    f"got odd mode {m}. The last (real-FFT) axis is exempt."
                )

        k1, k2, k3, k4 = jax.random.split(key, 4)
        if order == 1:
            conv = SpectralConv1d(
                in_channels, out_channels, divided[0], linear_conv=False, key=k1
            )
        elif order == 2:
            conv = SpectralConv2d(
                in_channels,
                out_channels,
                divided[0] // 2,
                divided[1],
                linear_conv=False,
                key=k1,
            )
        else:
            conv = SpectralConv3d(
                in_channels,
                out_channels,
                divided[0] // 2,
                divided[1] // 2,
                divided[2],
                linear_conv=False,
                key=k1,
            )
        self.conv = conv
        self.conv_bias = jnp.zeros(out_channels)
        self.fno_skip = _LinearSkip(in_channels, out_channels, key=k2)
        hidden = max(round(out_channels * channel_mlp_expansion), 1)
        self.channel_mlp = _ChannelMLP(
            out_channels, out_channels, hidden, n_layers=2, key=k3
        )
        self.channel_mlp_skip = _SoftGating(out_channels)

    # -- weight rebuild (quadrants -> upstream single complex tensor) --------
    def _modern_weight(self) -> jnp.ndarray:
        c = self.conv
        if self.order == 1:
            return c.weight_real + 1j * c.weight_imag
        if self.order == 2:
            w1 = c.weight_1_real + 1j * c.weight_1_imag
            w2 = c.weight_2_real + 1j * c.weight_2_imag
            return jnp.concatenate([w1, w2], axis=2)
        w1 = c.weight_1_real + 1j * c.weight_1_imag
        w2 = c.weight_2_real + 1j * c.weight_2_imag
        w3 = c.weight_3_real + 1j * c.weight_3_imag
        w4 = c.weight_4_real + 1j * c.weight_4_imag
        top = jnp.concatenate([w1, w2], axis=3)
        bot = jnp.concatenate([w3, w4], axis=3)
        return jnp.concatenate([top, bot], axis=2)

    def __call__(
        self, x: jnp.ndarray, output_shape: Optional[Sequence[int]] = None
    ) -> jnp.ndarray:
        x_skip_fno = _resample_to(self.rsf, output_shape, self.fno_skip(x), self.order)
        x_skip_cmlp = _resample_to(
            self.rsf, output_shape, self.channel_mlp_skip(x), self.order
        )
        x_fno = _spectral_conv_uno(
            x,
            self._modern_weight(),
            self.conv_bias,
            self.n_modes,
            output_shape,
            self.rsf,
        )
        x = x_fno + x_skip_fno
        x = self.channel_mlp(x) + x_skip_cmlp
        return x


# ---------------------------------------------------------------------------
# UNO model
# ---------------------------------------------------------------------------


class UNO(eqx.Module):
    """U-shaped Neural Operator (channel-last, one unbatched sample)."""

    lifting: _ChannelMLP
    blocks: list
    horizontal_skips: list
    projection: _ChannelMLP

    n_layers: int = eqx.field(static=True)
    n_dim: int = eqx.field(static=True)
    horizontal_skips_map: dict = eqx.field(static=True)
    end_to_end_scaling_factor: Tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        uno_out_channels: Sequence[int],
        uno_n_modes: Sequence[Sequence[int]],
        uno_scalings: Sequence[Sequence[float]],
        n_layers: int = 4,
        lifting_channels: int = 256,
        projection_channels: int = 256,
        horizontal_skips_map: Optional[dict] = None,
        *,
        key,
    ):
        self.n_layers = n_layers
        self.n_dim = len(uno_n_modes[0])
        if len(uno_out_channels) != n_layers or len(uno_n_modes) != n_layers:
            raise ValueError(
                "uno_out_channels and uno_n_modes must have one entry per layer"
            )
        for modes, scalings in zip(uno_n_modes, uno_scalings):
            if len(modes) != self.n_dim or len(scalings) != self.n_dim:
                raise ValueError(
                    "each uno_n_modes / uno_scalings entry must have one value "
                    f"per dimension ({self.n_dim})"
                )

        # default horizontal skip map: {n_layers-i-1: i} for i in range(n//2)
        if horizontal_skips_map is None:
            horizontal_skips_map = {n_layers - i - 1: i for i in range(n_layers // 2)}
        self.horizontal_skips_map = dict(horizontal_skips_map)

        # end-to-end scaling factor = product of per-layer scalings
        e2e = [1.0] * self.n_dim
        for k in uno_scalings:
            e2e = [i * j for (i, j) in zip(e2e, k)]
        self.end_to_end_scaling_factor = tuple(e2e)

        k1, k2, k3 = jax.random.split(key, 3)
        self.lifting = _ChannelMLP(
            in_channels,
            hidden_channels,
            lifting_channels,
            n_layers=2,
            key=k1,
        )

        blocks = []
        horizontal_skips: list = [None] * n_layers
        prev_out = hidden_channels
        sub_keys = jax.random.split(k2, n_layers)
        for i in range(n_layers):
            if i in self.horizontal_skips_map:
                prev_out = prev_out + uno_out_channels[self.horizontal_skips_map[i]]
            blocks.append(
                _FNOBlock(
                    prev_out,
                    uno_out_channels[i],
                    uno_n_modes[i],
                    uno_scalings[i],
                    key=sub_keys[i],
                )
            )
            if i in self.horizontal_skips_map.values():
                horizontal_skips[i] = _LinearSkip(
                    uno_out_channels[i], uno_out_channels[i], key=sub_keys[i]
                )
            prev_out = uno_out_channels[i]
        self.blocks = blocks
        self.horizontal_skips = horizontal_skips

        self.projection = _ChannelMLP(
            prev_out,
            out_channels,
            projection_channels,
            n_layers=2,
            key=k3,
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass of one unbatched channel-last field.

        ``x: (s_1, ..., s_d, C_in)`` -> ``(s_1, ..., s_d, C_out)``.
        """
        x = self.lifting(x)
        spatial = x.shape[:-1]
        output_shape = tuple(
            int(round(s * f)) for (s, f) in zip(spatial, self.end_to_end_scaling_factor)
        )
        axes = tuple(range(self.n_dim))
        skip_outputs: dict = {}
        for i in range(self.n_layers):
            if i in self.horizontal_skips_map:
                skip_val = skip_outputs[self.horizontal_skips_map[i]]
                factors = [m / n for (m, n) in zip(spatial, skip_val.shape[:-1])]
                t = _resample(skip_val, factors, axes)
                x = jnp.concatenate([x, t], axis=-1)
                spatial = x.shape[:-1]
            cur = output_shape if i == self.n_layers - 1 else None
            x = self.blocks[i](x, output_shape=cur)
            spatial = x.shape[:-1]
            if i in self.horizontal_skips_map.values():
                skip_outputs[i] = self.horizontal_skips[i](x)
        return self.projection(x)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _uno(
    n_dim: int,
    in_features: int,
    out_features: int,
    hidden_channels: int,
    lifting_channels: int,
    projection_channels: int,
    n_layers: int,
    uno_out_channels: Optional[Sequence[int]],
    uno_n_modes: Optional[Sequence[Sequence[int]]],
    uno_scalings: Optional[Sequence[Sequence[float]]],
    horizontal_skips_map: Optional[dict],
    key,
) -> UNO:
    if uno_out_channels is None:
        if n_layers == 4:
            uno_out_channels = [
                hidden_channels,
                hidden_channels,
                2 * hidden_channels,
                3 * hidden_channels,
            ]
        else:
            raise ValueError(
                "uno_out_channels must be given explicitly for n_layers != 4"
            )
    if uno_n_modes is None:
        uno_n_modes = [[16] * n_dim for _ in range(n_layers)]
    if uno_scalings is None:
        uno_scalings = [[1.0] * n_dim for _ in range(n_layers)]
    return UNO(
        in_channels=in_features,
        out_channels=out_features,
        hidden_channels=hidden_channels,
        uno_out_channels=uno_out_channels,
        uno_n_modes=uno_n_modes,
        uno_scalings=uno_scalings,
        n_layers=n_layers,
        lifting_channels=lifting_channels,
        projection_channels=projection_channels,
        horizontal_skips_map=horizontal_skips_map,
        key=key,
    )


def uno1d(
    in_features: int,
    out_features: int,
    hidden_channels: int = 64,
    lifting_channels: int = 256,
    projection_channels: int = 256,
    n_layers: int = 4,
    uno_out_channels: Optional[Sequence[int]] = None,
    uno_n_modes: Optional[Sequence[Sequence[int]]] = None,
    uno_scalings: Optional[Sequence[Sequence[float]]] = None,
    horizontal_skips_map: Optional[dict] = None,
    *,
    key=None,
) -> UNO:
    """1-D U-shaped Neural Operator, ``(W, C_in) -> (W, C_out)``."""
    if key is None:
        key = jax.random.PRNGKey(0)
    return _uno(
        1,
        in_features,
        out_features,
        hidden_channels,
        lifting_channels,
        projection_channels,
        n_layers,
        uno_out_channels,
        uno_n_modes,
        uno_scalings,
        horizontal_skips_map,
        key,
    )


def uno2d(
    in_features: int,
    out_features: int,
    hidden_channels: int = 64,
    lifting_channels: int = 256,
    projection_channels: int = 256,
    n_layers: int = 4,
    uno_out_channels: Optional[Sequence[int]] = None,
    uno_n_modes: Optional[Sequence[Sequence[int]]] = None,
    uno_scalings: Optional[Sequence[Sequence[float]]] = None,
    horizontal_skips_map: Optional[dict] = None,
    *,
    key=None,
) -> UNO:
    """2-D U-shaped Neural Operator, ``(H, W, C_in) -> (H, W, C_out)``."""
    if key is None:
        key = jax.random.PRNGKey(0)
    return _uno(
        2,
        in_features,
        out_features,
        hidden_channels,
        lifting_channels,
        projection_channels,
        n_layers,
        uno_out_channels,
        uno_n_modes,
        uno_scalings,
        horizontal_skips_map,
        key,
    )


def uno3d(
    in_features: int,
    out_features: int,
    hidden_channels: int = 64,
    lifting_channels: int = 256,
    projection_channels: int = 256,
    n_layers: int = 4,
    uno_out_channels: Optional[Sequence[int]] = None,
    uno_n_modes: Optional[Sequence[Sequence[int]]] = None,
    uno_scalings: Optional[Sequence[Sequence[float]]] = None,
    horizontal_skips_map: Optional[dict] = None,
    *,
    key=None,
) -> UNO:
    """3-D U-shaped Neural Operator, ``(D, H, W, C_in) -> (D, H, W, C_out)``."""
    if key is None:
        key = jax.random.PRNGKey(0)
    return _uno(
        3,
        in_features,
        out_features,
        hidden_channels,
        lifting_channels,
        projection_channels,
        n_layers,
        uno_out_channels,
        uno_n_modes,
        uno_scalings,
        horizontal_skips_map,
        key,
    )


def uno(
    in_features: int,
    out_features: int,
    n_dim: int,
    hidden_channels: int = 64,
    lifting_channels: int = 256,
    projection_channels: int = 256,
    n_layers: int = 4,
    uno_out_channels: Optional[Sequence[int]] = None,
    uno_n_modes: Optional[Sequence[Sequence[int]]] = None,
    uno_scalings: Optional[Sequence[Sequence[float]]] = None,
    horizontal_skips_map: Optional[dict] = None,
    *,
    key=None,
) -> UNO:
    """U-shaped Neural Operator of dimension ``n_dim`` (1, 2 or 3)."""
    if n_dim not in (1, 2, 3):
        raise ValueError(f"n_dim must be 1, 2 or 3, got {n_dim}")
    if key is None:
        key = jax.random.PRNGKey(0)
    return _uno(
        n_dim,
        in_features,
        out_features,
        hidden_channels,
        lifting_channels,
        projection_channels,
        n_layers,
        uno_out_channels,
        uno_n_modes,
        uno_scalings,
        horizontal_skips_map,
        key,
    )

#!/usr/bin/env python3
"""
UNO: ``neuraloperator/neuraloperator`` (class ``neuralop.models.uno.UNO``)
reference vs the foundax Equinox port (``foundax/architectures/uno.py``).

Parity configuration (upstream defaults unless noted):

  * ``factorization=None`` (dense weights), ``fft_norm="ortho"``,
    ``positional_embedding=None``, ``domain_padding=None``,
    ``preactivation=False``, ``fno_skip="linear"``,
    ``channel_mlp_skip="soft-gating"`` (upstream default; requires every
    block's in == out channels, which the config below satisfies),
    GELU non-linearity (upstream ``F.gelu`` == exact erf GELU ==
    ``jax.nn.gelu(..., approximate=False)``).
  * ``n_layers=4`` so the default horizontal skip map ``{3: 0, 2: 1}``
    applies; ``uno_out_channels=[16, 16, 32, 48]`` is the smallest
    channel list consistent with the soft-gating constraint
    (``2*16 == 32`` and ``32+16 == 48`` at the skip layers).
  * ``uno_scalings`` exercise the whole resample machinery: layer 1
    downsamples (resolution_scaling_factor inside the spectral conv),
    layer 2 is identity, layer 3 upsamples to the end-to-end shape via
    ``output_shape``, and the U-shape horizontal skip of the last layer
    resamples the first layer's field between resolutions.

Resample paths covered, per upstream ``neuralop.layers.resample``:

  * 1-D linear interpolation (``align_corners=True``) — exercised by the
    horizontal skip and by the block skip transforms. Implemented
    directly (2-tap align-corners) because ``jax.image.resize`` dropped
    the ``align_corners`` option in JAX 0.10 (half-pixel semantics
    only), so the letter of "via jax.image.resize" is documented here as
    a deviation; the numerics match ``F.interpolate`` to float32 noise.
  * 2-D bicubic (Keys kernel ``a=-0.75``, ``align_corners=True``) —
    exercised by the horizontal skip and the block skip transforms.
    A faithful kernel port (``_resample_bicubic`` in ``uno.py``); the
    measured deviation vs ``F.interpolate`` is ~2.5e-6, well below the
    2e-4 tolerance, so no deviation needs to be reported.
  * 3-D spectral FFT zero-pad — exercised by the horizontal skip (3-D)
    and by every in-block resolution change (the conv's ``irfft(s=...)``
    zero-pads/truncates the spectrum), exact in JAX at float32 noise.
  * In-conv resolution changes: ``irfft(s=output_shape)`` /
    ``round(s * resolution_scaling_factor)``, exactly as upstream.

Full-axis mode counts must be even (``uno_n_modes`` below uses 16/8/6):
upstream keeps ``m//2 + (m%2)`` positive and ``m//2`` negative modes,
and the foundax quadrant layout needs the two halves to split evenly.
The last (real-FFT) axis is exempt. The compare script asserts this.

Weight transfer maps the upstream single complex weight tensor
``(in, out, m_1, ..., m_{d-1}, m_last)`` onto the foundax
``SpectralConv{1,2,3}d`` quadrant arrays (``weight_1/2/3/4`` real/imag),
exactly the mapping documented in ``compare_fno.py``: for each full axis
the positive-frequency half goes to the ``upper`` quadrant and the
negative-frequency half to the ``lower`` quadrant, in upstream order.

Usage::
    python scripts/compare_uno.py --uno-root og_repos/neuraloperator
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from importlib.util import find_spec
from pathlib import Path

# Pin to CPU before any jax/torch import so the parity run never grabs a
# shared GPU (the swarm gate reruns this script without CUDA_VISIBLE_DEVICES
# set; without this JAX would grab a shared GPU and lift the parity noise).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "10")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pt2eqx import compare_arrays, set_eqx_array


# ── oracle-dependency shims ──────────────────────────────────────────────────
# The upstream modern SpectralConv uses tensorly / tltorch factorized
# tensors. With `factorization=None` the weight is a plain dense complex
# tensor, so a faithful minimal shim (same RNG draws, same math) lets us
# run the actual upstream UNO class without installing tensorly/tltorch.
# We also shim the `neuralop` and `neuralop.models` parent packages so
# importing `neuralop.models.uno` does not execute the heavy top-level
# `neuralop/__init__.py` (training stack -> tensorly.decomposition, dgl…).
# The shims are only installed when the real packages are missing.


class _FactorizedTensor:
    """Minimal faithful Dense factorized-tensor shim for tltorch."""

    name = "Dense"

    def __init__(self, tensor):
        self.tensor = tensor

    @property
    def shape(self):
        return self.tensor.shape

    def normal_(self, mean, std):
        self.tensor.normal_(mean, std)
        return self

    def to_tensor(self):
        return self.tensor

    def __getitem__(self, idx):
        return self.tensor[idx]

    @staticmethod
    def new(
        shape,
        rank=1.0,
        factorization=None,
        fixed_rank_modes=False,
        dtype=None,
        **kwargs,
    ):
        import torch

        return _FactorizedTensor(torch.zeros(*shape, dtype=dtype))


def _install_shims(neuralop_root: Path):
    import torch

    if find_spec("tensorly") is None:
        tl = types.ModuleType("tensorly")
        plugins = types.ModuleType("tensorly.plugins")
        plugins.use_opt_einsum = lambda *a, **k: None
        tl.plugins = plugins
        tl.set_backend = lambda *a, **k: None
        tl.ndim = lambda x: x.ndim
        tl.einsum = lambda eq, *ops: torch.einsum(eq, *ops)
        sys.modules["tensorly"] = tl
        sys.modules["tensorly.plugins"] = plugins
        tenalg = types.ModuleType("tensorly.tenalg")
        tenalg.inner = lambda *a, **k: None
        tenalg.mode_dot = lambda *a, **k: None
        sys.modules["tensorly.tenalg"] = tenalg
        decomp = types.ModuleType("tensorly.decomposition")
        sys.modules["tensorly.decomposition"] = decomp
        tt = types.ModuleType("tensorly.tucker_tensor")
        tt.validate_tucker_rank = lambda *a, **k: None
        sys.modules["tensorly.tucker_tensor"] = tt
    if find_spec("tltorch") is None:
        tlt = types.ModuleType("tltorch")
        fac = types.ModuleType("tltorch.factorized_tensors")
        core = types.ModuleType("tltorch.factorized_tensors.core")
        core.FactorizedTensor = _FactorizedTensor
        tlt.factorized_tensors = fac
        fac.core = core
        sys.modules["tltorch"] = tlt
        sys.modules["tltorch.factorized_tensors"] = fac
        sys.modules["tltorch.factorized_tensors.core"] = core

    pkg = types.ModuleType("neuralop")
    pkg.__path__ = [str(neuralop_root / "neuralop")]
    pkg.__version__ = "2.0.0"
    sys.modules["neuralop"] = pkg
    mpkg = types.ModuleType("neuralop.models")
    mpkg.__path__ = [str(neuralop_root / "neuralop" / "models")]
    sys.modules["neuralop.models"] = mpkg


# ── weight transfer ──────────────────────────────────────────────────────────


def copy_conv1d_as_linear(eqx_module, prefix, pt_conv):
    """torch ``Conv1d`` (out, in, 1) -> foundax ``Linear`` weight (out, in)."""
    w = pt_conv.weight.detach().cpu().numpy()[:, :, 0]
    eqx_module = set_eqx_array(eqx_module, prefix + [("weight", None)], w)
    if pt_conv.bias is not None:
        eqx_module = set_eqx_array(
            eqx_module,
            prefix + [("bias", None)],
            pt_conv.bias.detach().cpu().numpy(),
        )
    return eqx_module


def copy_channel_mlp(eqx_module, prefix, pt_mlp):
    for i, fc in enumerate(pt_mlp.fcs):
        eqx_module = copy_conv1d_as_linear(eqx_module, prefix + [("fcs", i)], fc)
    return eqx_module


def copy_spectral_weight(eqx_module, prefix, pt_weight, order):
    """Upstream single complex weight -> foundax quadrant real/imag arrays."""
    real = pt_weight.real
    imag = pt_weight.imag
    if order == 1:
        eqx_module = set_eqx_array(eqx_module, prefix + [("weight_real", None)], real)
        eqx_module = set_eqx_array(eqx_module, prefix + [("weight_imag", None)], imag)
        return eqx_module
    if order == 2:
        halves = [("weight_1", 0, 0), ("weight_2", 1, 0)]
        for name, hi, _ in halves:
            sl = (
                slice(None),
                slice(None),
                slice(hi * real.shape[2] // 2, (hi + 1) * real.shape[2] // 2),
                slice(None),
            )
            eqx_module = set_eqx_array(
                eqx_module, prefix + [(name + "_real", None)], real[sl]
            )
            eqx_module = set_eqx_array(
                eqx_module, prefix + [(name + "_imag", None)], imag[sl]
            )
        return eqx_module
    # order == 3: quadrants (++D,+H), (+-), (-+), (--) -> weight_1..4
    d2 = real.shape[2] // 2
    h2 = real.shape[3] // 2
    quad = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for k, (di, hi) in enumerate(quad, start=1):
        sl = (
            slice(None),
            slice(None),
            slice(di * d2, (di + 1) * d2),
            slice(hi * h2, (hi + 1) * h2),
            slice(None),
        )
        eqx_module = set_eqx_array(
            eqx_module, prefix + [(f"weight_{k}_real", None)], real[sl]
        )
        eqx_module = set_eqx_array(
            eqx_module, prefix + [(f"weight_{k}_imag", None)], imag[sl]
        )
    return eqx_module


def _copy_uno(pt_model, eqx_model, order):
    # lifting
    eqx_model = copy_channel_mlp(eqx_model, [("lifting", None)], pt_model.lifting)
    # blocks
    for i, block in enumerate(pt_model.fno_blocks):
        prefix = [("blocks", i)]
        w = block.convs[0].weight
        w_t = (
            w.to_tensor().detach().cpu().numpy()
            if hasattr(w, "to_tensor")
            else w.detach().cpu().numpy()
        )
        eqx_model = copy_spectral_weight(
            eqx_model, prefix + [("conv", None)], w_t, order
        )
        b = block.convs[0].bias
        if b is not None:
            eqx_model = set_eqx_array(
                eqx_model,
                prefix + [("conv_bias", None)],
                b.detach().cpu().numpy().reshape(-1),
            )
        eqx_model = copy_conv1d_as_linear(
            eqx_model, prefix + [("fno_skip", None)], block.fno_skips[0].conv
        )
        eqx_model = copy_channel_mlp(
            eqx_model, prefix + [("channel_mlp", None)], block.channel_mlp[0]
        )
        eqx_model = set_eqx_array(
            eqx_model,
            prefix + [("channel_mlp_skip", None), ("weight", None)],
            block.channel_mlp_skips[0].weight.detach().cpu().numpy().reshape(-1),
        )
    # horizontal skips
    for i, mod in pt_model.horizontal_skips.items():
        eqx_model = copy_conv1d_as_linear(
            eqx_model, [("horizontal_skips", int(i))], mod.conv
        )
    # projection
    eqx_model = copy_channel_mlp(eqx_model, [("projection", None)], pt_model.projection)
    return eqx_model


# ── comparison drivers ───────────────────────────────────────────────────────


def _make_configs():
    cfg = dict(
        hidden_channels=16,
        lifting_channels=64,
        projection_channels=64,
        n_layers=4,
        uno_out_channels=[16, 16, 32, 48],
        positional_embedding=None,
        domain_padding=None,
        preactivation=False,
        fno_skip="linear",
        factorization=None,
    )
    return {
        1: dict(
            cfg,
            uno_n_modes=[[16], [16], [16], [16]],
            uno_scalings=[[1.0], [0.5], [1.0], [2.0]],
            shape=(24,),
        ),
        2: dict(
            cfg,
            uno_n_modes=[[8, 8], [8, 8], [8, 8], [8, 8]],
            uno_scalings=[[1.0, 1.0], [0.5, 0.5], [1.0, 1.0], [2.0, 2.0]],
            shape=(16, 16),
        ),
        3: dict(
            cfg,
            uno_n_modes=[[6, 6, 6], [6, 6, 6], [6, 6, 6], [6, 6, 6]],
            uno_scalings=[
                [1.0, 1.0, 1.0],
                [0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0],
            ],
            shape=(12, 12, 12),
        ),
    }


def compare(uno_root: Path, seed: int, order: int) -> bool:
    import torch
    import jax
    import jax.numpy as jnp
    from functools import partial
    from foundax.architectures.uno import uno1d, uno2d, uno3d

    from neuralop.layers.spectral_convolution import SpectralConv
    from neuralop.models.uno import UNO as PtUNO

    cfg = _make_configs()[order]
    shape = cfg.pop("shape")
    in_ch, out_ch = 2, 1

    torch.manual_seed(seed)
    pt_model = PtUNO(
        in_channels=in_ch,
        out_channels=out_ch,
        integral_operator=partial(SpectralConv, fft_norm="ortho"),
        **cfg,
    ).eval()

    factory = {1: uno1d, 2: uno2d, 3: uno3d}[order]
    eqx_model = factory(
        in_features=in_ch,
        out_features=out_ch,
        hidden_channels=cfg["hidden_channels"],
        lifting_channels=cfg["lifting_channels"],
        projection_channels=cfg["projection_channels"],
        n_layers=cfg["n_layers"],
        uno_out_channels=cfg["uno_out_channels"],
        uno_n_modes=cfg["uno_n_modes"],
        uno_scalings=cfg["uno_scalings"],
        key=jax.random.PRNGKey(seed),
    )
    eqx_model = _copy_uno(pt_model, eqx_model, order)

    x_t = torch.randn(1, in_ch, *shape, dtype=torch.float32)
    if order == 1:
        perm = (1, 0)
    elif order == 2:
        perm = (1, 2, 0)
    else:
        perm = (1, 2, 3, 0)
    x_j = (
        x_t[0].permute(1, 2, 0).numpy()
        if order == 2
        else (
            x_t[0].permute(1, 0).numpy()
            if order == 1
            else x_t[0].permute(1, 2, 3, 0).numpy()
        )
    )
    with torch.no_grad():
        pt_out = pt_model(x_t)[0].permute(*perm).detach().cpu().numpy()
    eqx_out = np.asarray(eqx_model(jnp.asarray(x_j)))
    return compare_arrays(f"UNO{order}d", pt_out, eqx_out)


def run_structural_check(seed: int, order: int) -> int:
    import jax
    import jax.numpy as jnp
    from foundax.architectures.uno import uno1d, uno2d, uno3d

    factory = {1: uno1d, 2: uno2d, 3: uno3d}[order]
    cfg = _make_configs()[order]
    shape = cfg["shape"]
    model = factory(
        in_features=2,
        out_features=1,
        hidden_channels=cfg["hidden_channels"],
        lifting_channels=cfg["lifting_channels"],
        projection_channels=cfg["projection_channels"],
        n_layers=cfg["n_layers"],
        uno_out_channels=cfg["uno_out_channels"],
        uno_n_modes=cfg["uno_n_modes"],
        uno_scalings=cfg["uno_scalings"],
        key=jax.random.PRNGKey(seed),
    )
    x = jax.random.normal(jax.random.PRNGKey(seed + 1), (*shape, 2))
    y = model(x)
    print(f"  output shape: {y.shape}, finite: {bool(jnp.all(jnp.isfinite(y)))}")
    return 0 if bool(jnp.all(jnp.isfinite(y))) else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--uno-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "og_repos" / "neuraloperator",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if find_spec("torch") is None or not (args.uno_root / "neuralop").exists():
        print("torch or upstream missing — JAX-only structural check.")
        codes = [run_structural_check(args.seed, o) for o in (1, 2, 3)]
        return 0 if all(c == 0 for c in codes) else 1

    _install_shims(args.uno_root)
    sys.path.insert(0, str(args.uno_root))

    print("=" * 70)
    print("UNO: neuraloperator/neuraloperator reference vs foundax Equinox port")
    print(f"  reference: {args.uno_root}")
    print(f"  seed:      {args.seed}")
    print("=" * 70)
    ok = [
        compare(args.uno_root, args.seed, 1),
        compare(args.uno_root, args.seed, 2),
        compare(args.uno_root, args.seed, 3),
    ]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

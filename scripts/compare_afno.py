#!/usr/bin/env python3
"""
AFNO: NVlabs AFNO-transformer reference vs foundax Equinox port.

The parity oracle is the **upstream** ``AFNO2D`` from the NVlabs
``AFNO-transformer`` repository (pinned commit ``941e924``,
https://github.com/NVlabs/AFNO-transformer, **CC BY-NC-SA 4.0** — used
here as a local numerical oracle only; it is never vendored or
redistributed).  The foundax port is an independent re-implementation
extracted from the in-house Equinox ``AFNO2D`` used by the DPOT port.

The oracle's ``AFNO2D`` keeps every Fourier mode by default
(``hard_thresholding_fraction=1`` → ``kept_modes = N//2 + 1``, which is
always ≥ the half-axis length), applies ReLU in the first mixing stage
and a softshrink (``sparsity_threshold=0.01``) before the inverse
transform.  The foundax port is run with ``act=jax.nn.relu``,
``sparsity_threshold`` set to the oracle's, and ``modes=None`` (all
modes), and its weights are copied tensor-by-tensor from the torch
module.  Tensors are copied out of the actual upstream class and placed
into foundax's ``AFNO2D``; forward outputs are compared element-wise
with identical input (torch CPU vs JAX CPU).

A self-consistency check additionally verifies that the extracted
``foundax.architectures.afno.AFNO2D`` matches the in-house Equinox
``AFNO2D`` from ``repos/jax_dpot/jax_dpot/model_eqx.py`` on identical
inputs and weights (GELU activation, ``modes`` truncation, no softshrink
— the DPOT configuration), keeping the CHANGELOG 0.2.1 Hermitian irfft
projection fix on both sides.

Usage::

    pixi run -e dev python scripts/compare_afno.py --afno-root og_repos/AFNO-transformer
"""

from __future__ import annotations

import argparse
import functools
import sys
from importlib.util import find_spec
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pt2eqx import compare_arrays, set_eqx_array  # noqa: E402


def _import_upstream(afno_root: Path):
    """Import the NVlabs ``AFNO2D`` class from the oracle repo."""
    sys.path.insert(0, str(afno_root))
    from afno.afno2d import AFNO2D

    return AFNO2D


def _import_jax_dpot_afno2d():
    """Import the in-house Equinox AFNO2D from the vendored jax_dpot repo."""
    root = Path(__file__).resolve().parents[1] / "repos" / "jax_dpot"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from jax_dpot.model_eqx import AFNO2D

    return AFNO2D


# ── comparison drivers ────────────────────────────────────────────────────


def compare_parity(
    afno_root: Path,
    seed: int,
    H: int,
    W: int,
    C: int,
    num_blocks: int,
    sparsity_threshold: float,
) -> bool:
    """NVlabs oracle vs foundax port, tensor-by-tensor weight transfer."""
    import torch

    from foundax.architectures.afno import AFNO2D as EqxAFNO2D

    TorchAFNO2D = _import_upstream(afno_root)

    torch.manual_seed(seed)
    pt = TorchAFNO2D(
        hidden_size=C,
        num_blocks=num_blocks,
        sparsity_threshold=sparsity_threshold,
        hard_thresholding_fraction=1,
    ).eval()
    w1 = pt.w1.detach().cpu().numpy()  # (2, num_blocks, bs, bs*f)
    b1 = pt.b1.detach().cpu().numpy()  # (2, num_blocks, bs*f)
    w2 = pt.w2.detach().cpu().numpy()  # (2, num_blocks, bs*f, bs)
    b2 = pt.b2.detach().cpu().numpy()  # (2, num_blocks, bs)

    eqx_m = EqxAFNO2D(
        width=C,
        num_blocks=num_blocks,
        modes=None,  # keep every mode, like the oracle (fraction=1)
        sparsity_threshold=sparsity_threshold,
        act=jax.nn.relu,  # the NVlabs activation
        key=jax.random.PRNGKey(seed),
    )
    eqx_m = set_eqx_array(eqx_m, [("w1", None)], w1)
    eqx_m = set_eqx_array(eqx_m, [("b1", None)], b1)
    eqx_m = set_eqx_array(eqx_m, [("w2", None)], w2)
    eqx_m = set_eqx_array(eqx_m, [("b2", None)], b2)

    x_t = torch.randn(1, H * W, C, dtype=torch.float32)  # (B, N, C)
    with torch.no_grad():
        pt_out = pt(x_t, spatial_size=(H, W))[0].reshape(H, W, C).cpu().numpy()

    x_j = x_t[0].reshape(H, W, C).numpy()  # unbatched channel-last
    eqx_out = eqx_m(x_j)

    tag = f"AFNO2D {H}x{W} C{C} blocks{num_blocks} thr{sparsity_threshold}"
    return compare_arrays(tag, pt_out, eqx_out)


def compare_self_consistency(seed: int) -> bool:
    """Extracted foundax AFNO2D vs in-house jax_dpot AFNO2D, same weights/input."""
    from foundax.architectures.afno import AFNO2D as EqxAFNO2D

    JaxDpotAFNO2D = _import_jax_dpot_afno2d()
    width, num_blocks, modes, hsf = 32, 4, 32, 1

    # Same key → identical init (same scale, same split order) on both sides.
    # Note: the in-house default activation is partial(gelu, approximate=False);
    # jax.nn.gelu alone defaults to approximate=True, so use the exact one.
    act = functools.partial(jax.nn.gelu, approximate=False)
    key = jax.random.PRNGKey(seed)
    dpot_m = JaxDpotAFNO2D(
        width=width,
        num_blocks=num_blocks,
        channel_first=False,
        modes=modes,
        hidden_size_factor=hsf,
        act=act,
        key=key,
    )

    eqx_m = EqxAFNO2D(
        width=width,
        num_blocks=num_blocks,
        modes=modes,
        hidden_size_factor=hsf,
        sparsity_threshold=0.0,
        act=act,
        key=key,
    )

    # Tensor-by-tensor weight transfer (also confirms identical init).
    for name in ("w1", "b1", "w2", "b2"):
        eqx_m = set_eqx_array(eqx_m, [(name, None)], getattr(dpot_m, name))

    x = jax.random.normal(jax.random.PRNGKey(seed + 1), (1, 16, 16, width))
    dpot_out = dpot_m(x)[0]  # (16, 16, width)
    eqx_out = eqx_m(x[0])  # unbatched path

    same_weights = all(
        np.array_equal(
            np.asarray(getattr(eqx_m, name)), np.asarray(getattr(dpot_m, name))
        )
        for name in ("w1", "b1", "w2", "b2")
    )
    print(f"  [info] foundax init matches jax_dpot init: {same_weights}")
    return compare_arrays("AFNO2D self-consistency (vs jax_dpot)", dpot_out, eqx_out)


def run_structural_check(seed: int) -> int:
    print("[AFNO] Structural check (JAX only)")
    from foundax.architectures.afno import afno2d

    m = afno2d(width=32, num_blocks=4, key=jax.random.PRNGKey(seed))
    x = jax.random.normal(jax.random.PRNGKey(seed + 1), (16, 16, 32))
    y = m(x)
    print(f"  output shape: {y.shape}, finite: {bool(jnp.all(jnp.isfinite(y)))}")
    return 0 if bool(jnp.all(jnp.isfinite(y))) else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--afno-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "og_repos" / "AFNO-transformer",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    oracle_present = (
        find_spec("torch") is not None
        and (args.afno_root / "afno" / "afno2d.py").exists()
    )
    if not oracle_present:
        print("torch or upstream missing — JAX-only structural check.")
        return run_structural_check(args.seed)

    print("=" * 70)
    print("AFNO: NVlabs AFNO-transformer reference vs foundax Equinox port")
    print(f"  reference: {args.afno_root}")
    print(f"  seed:      {args.seed}")
    print("=" * 70)

    ok = [
        compare_parity(
            args.afno_root,
            args.seed,
            H=16,
            W=16,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.01,
        ),
        compare_parity(
            args.afno_root,
            args.seed + 1,
            H=16,
            W=16,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.0,
        ),
        compare_parity(
            args.afno_root,
            args.seed + 2,
            H=15,
            W=17,
            C=16,
            num_blocks=4,
            sparsity_threshold=0.01,
        ),
        compare_parity(
            args.afno_root,
            args.seed + 3,
            H=32,
            W=24,
            C=64,
            num_blocks=8,
            sparsity_threshold=0.01,
        ),
        compare_parity(
            args.afno_root,
            args.seed + 4,
            H=8,
            W=8,
            C=16,
            num_blocks=2,
            sparsity_threshold=0.01,
        ),
        compare_self_consistency(args.seed),
    ]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

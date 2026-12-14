#!/usr/bin/env python3
"""
LNO: ``qianyingcao/Laplace-Neural-Operator`` reference vs foundax Equinox port.

Parity target: the **variant-1** module ``3D_shallow/LNO.py`` of the
Laplace-Neural-Operator repository, pinned at commit ``78c64ef``
(trainable poles/residues -- NOT the 2-D Burger FNO-style steady-state
variant). The Laplace transform runs along the time axis plus the two
spatial axes of the input field.

Upstream is a training *script* (importing it would run data loading and the
training loop), so the reference classes ``PR3d`` and ``LNO3d`` are executed
from their literal source via ``ast`` -- only the two ``ClassDef`` nodes are
compiled and exec'd, in a namespace holding ``torch`` / ``nn`` / ``F`` /
``Parameter`` / ``numpy``. The sibling modules the script imports
(``utilities3.py``, ``Adam.py``, ``AE.py``) are shimmed into ``sys.modules``
(real files loaded when their dependencies are present, stub modules
otherwise); the extracted classes do not reference them. ``PR3d.forward``
reads the time/space grids from the module globals ``T``, ``X``, ``Y`` and
calls ``.cuda()`` on them, so this script sets those globals to CPU
``linspace(0, 1, n)`` tensors and patches ``torch.Tensor.cuda`` to the
identity for the reference forward (CPU-only discipline).

Parameterization mapping (upstream -> foundax) is one-to-one:

* ``LNO3d.fc0`` (``Linear(4, width)``)  ->  ``LNO3d.fc0`` (``Linear(in_channels + 3, width)``, ``in_channels=1`` for parity);
* ``LNO3d.conv{i}.weights_pole{1,2,3}``  ->  ``LNO3d.convs[i].pole{1,2,3}``  (complex64, no transposition);
* ``LNO3d.conv{i}.weights_residue``      ->  ``LNO3d.convs[i].residue``     (complex64, no transposition);
* ``LNO3d.w{i}`` (``Conv3d(width, width, 1)``, weight ``(out, in, 1, 1, 1)``) ->  ``LNO3d.ws[i]``
  (``eqx.nn.Conv3d`` uses the identical PyTorch weight layout -- direct copy);
* ``LNO3d.fc1`` / ``LNO3d.fc2``          ->  ``LNO3d.fc1`` / ``LNO3d.fc2``;
* ``LNO3d.norm`` (``InstanceNorm3d``, affine=False, track_running_stats=False) -> ``LNO3d.norm``
  (statistics-only, no parameters to copy).

The grids are identical on both sides: the reference computes its grids from
the batch input shape (``get_grid``) and its ``T``/``X``/``Y`` globals, and
foundax computes the same ``linspace(0, 1, n)`` grids from the input shape,
so the parity holds for any input shape with ``n >= 2`` per axis.

Usage::
    python scripts/compare_lno.py --lno-root og_repos/Laplace-Neural-Operator
"""

from __future__ import annotations

import argparse
import ast
import importlib
import sys
import types
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pt2eqx import compare_arrays, copy_linear, set_eqx_array


# ── upstream loading (literal class source + sibling shims) ───────────────


def _shim_siblings(lno_dir: Path) -> None:
    """Register ``3D_shallow``'s sibling modules in ``sys.modules``.

    The upstream ``LNO.py`` imports ``utilities3``, ``Adam`` and ``AE``; the
    extracted classes never use them, but the names must be importable for a
    faithful in-place load. Real files are loaded when their (heavy) optional
    dependencies are present; otherwise a minimal stub module is registered.
    """
    sys.path.insert(0, str(lno_dir))
    for name in ("utilities3", "Adam", "AE"):
        if name in sys.modules:
            continue
        try:
            sys.modules[name] = importlib.import_module(name)
        except Exception:
            sys.modules[name] = types.ModuleType(name)


def _load_upstream(lno_root: Path):
    """Exec the literal source of upstream ``PR3d`` and ``LNO3d`` (variant 1).

    Returns ``(PR3d, LNO3d, ns)`` where ``ns`` is the exec namespace -- set
    ``ns["T"]`` / ``ns["X"]`` / ``ns["Y"]`` to the grid tensors before the
    reference forward.
    """
    import torch

    lno_dir = lno_root / "3D_shallow"
    src = lno_dir / "LNO.py"
    if not src.exists():
        raise FileNotFoundError(f"upstream LNO.py not found at {src}")
    _shim_siblings(lno_dir)
    tree = ast.parse(src.read_text())
    ns = {
        "torch": torch,
        "np": np,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "Parameter": torch.nn.Parameter,
        "partial": partial,
    }
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("PR3d", "LNO3d"):
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, str(src), "exec"), ns)
    return ns["PR3d"], ns["LNO3d"], ns


class _cuda_identity:
    """CPU-only stand-in: make ``Tensor.cuda()`` a no-op for the reference forward."""

    def __enter__(self):
        import torch

        self._orig = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self
        return self

    def __exit__(self, *exc):
        import torch

        torch.Tensor.cuda = self._orig
        return False


# ── weight transfer ────────────────────────────────────────────────────────


def _copy_complex_param(eqx_module, prefix, name, pt_value):
    """Copy a complex64 PyTorch parameter into a foundax complex array field."""
    value = np.asarray(pt_value.detach().cpu().numpy(), dtype=np.complex64)
    return set_eqx_array(eqx_module, prefix + [(name, None)], value)


def _transfer_weights(eqx_model, pt_model):
    """Copy every trainable tensor of the upstream model into the foundax model."""
    eqx_model = copy_linear(eqx_model, [("fc0", None)], pt_model.fc0)
    for i in range(4):
        pt_conv = getattr(pt_model, f"conv{i}")
        eqx_model = _copy_complex_param(
            eqx_model, [("convs", i)], "pole1", pt_conv.weights_pole1
        )
        eqx_model = _copy_complex_param(
            eqx_model, [("convs", i)], "pole2", pt_conv.weights_pole2
        )
        eqx_model = _copy_complex_param(
            eqx_model, [("convs", i)], "pole3", pt_conv.weights_pole3
        )
        eqx_model = _copy_complex_param(
            eqx_model, [("convs", i)], "residue", pt_conv.weights_residue
        )
        pt_w = getattr(pt_model, f"w{i}")
        # eqx.nn.Conv3d uses the PyTorch weight layout (out, in, kD, kH, kW) — direct copy;
        # its bias is stored (out, 1, 1, 1), so the flat PyTorch bias is reshaped.
        eqx_model = set_eqx_array(
            eqx_model, [("ws", i), ("weight", None)], pt_w.weight.detach().cpu().numpy()
        )
        bias = pt_w.bias.detach().cpu().numpy()
        eqx_model = set_eqx_array(
            eqx_model,
            [("ws", i), ("bias", None)],
            bias.reshape(bias.shape[0], 1, 1, 1),
        )
    eqx_model = copy_linear(eqx_model, [("fc1", None)], pt_model.fc1)
    eqx_model = copy_linear(eqx_model, [("fc2", None)], pt_model.fc2)
    return eqx_model


# ── comparison drivers ─────────────────────────────────────────────────────


def compare_case(lno_root: Path, seed: int, width: int, modes, shape) -> bool:
    import torch
    import jax
    from foundax.architectures.lno import LNO3d

    PR3d, LNO3d_up, ns = _load_upstream(lno_root)
    T, X, Y = shape
    m1, m2, m3 = modes

    # upstream grids, read as globals inside PR3d.forward
    ns["T"] = torch.linspace(0, 1, T).reshape(1, T)
    ns["X"] = torch.linspace(0, 1, X).reshape(1, X)
    ns["Y"] = torch.linspace(0, 1, Y).reshape(1, Y)

    torch.manual_seed(seed)
    pt_model = LNO3d_up(width, m1, m2, m3).eval()

    eqx_model = LNO3d(
        in_channels=1,
        width=width,
        modes1=m1,
        modes2=m2,
        modes3=m3,
        out_channels=1,
        hidden=64,
        key=jax.random.PRNGKey(seed),
    )
    eqx_model = _transfer_weights(eqx_model, pt_model)

    x_t = torch.randn(1, T, X, Y, 1, dtype=torch.float32)  # (B, T, X, Y, C)
    x_j = x_t[0].numpy()  # (T, X, Y, C), identical values
    with torch.no_grad(), _cuda_identity():
        pt_out = pt_model(x_t)[0].detach().cpu().numpy()  # (T, X, Y, 1)
    eqx_out = eqx_model(x_j)
    return compare_arrays("LNO3d", pt_out, eqx_out, atol=2e-4, rtol=0.0)


def run_structural_check(seed: int) -> int:
    import jax
    import jax.numpy as jnp
    from foundax.architectures.lno import lno3d

    print("[LNO] Structural check (JAX only)")
    m = lno3d(width=8, modes=(2, 2, 2), key=jax.random.PRNGKey(seed))
    x = jax.random.normal(jax.random.PRNGKey(seed + 1), (8, 8, 8, 1))
    y = m(x)
    print(f"  output shape: {y.shape}, finite: {bool(jnp.all(jnp.isfinite(y)))}")
    return 0 if bool(jnp.all(jnp.isfinite(y))) else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--lno-root",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "og_repos"
        / "Laplace-Neural-Operator",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if (
        find_spec("torch") is None
        or not (args.lno_root / "3D_shallow" / "LNO.py").exists()
    ):
        print("torch or upstream missing — JAX-only structural check.")
        return run_structural_check(args.seed)

    print("=" * 70)
    print(
        "LNO: qianyingcao/Laplace-Neural-Operator (3D_shallow, variant 1) vs foundax Equinox port"
    )
    print(f"  reference: {args.lno_root}")
    print(f"  seed:      {args.seed}")
    print("=" * 70)
    cases = [
        (8, (2, 2, 2), (8, 8, 8)),
        (4, (3, 2, 2), (10, 6, 8)),
    ]
    ok = [
        compare_case(args.lno_root, args.seed + i, width, modes, shape)
        for i, (width, modes, shape) in enumerate(cases)
    ]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

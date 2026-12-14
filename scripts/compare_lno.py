#!/usr/bin/env python3
"""
LNO: ``qianyingcao/Laplace-Neural-Operator`` reference vs foundax Equinox port.

Parity targets (all at the pinned commit ``78c64ef``, trainable poles/residues
-- the variant-1 Laplace layers, NOT the 2-D Burger FNO-style steady-state
variant):

* **3-D** -- ``3D_shallow/LNO.py`` ``PR3d`` / ``LNO3d``. The Laplace transform
  runs along the time axis plus the two spatial axes of the input field.
* **1-D** -- ``PR`` / ``LNO1d`` embedded in the 1-D problem ``main.py`` files.
  The ``PR`` class is identical across all six 1-D folders (``1D_Duffing_c0`` /
  ``1D_Duffing_c05`` / ``1D_Lorenz_rho5`` / ``1D_Lorenz_rho10`` /
  ``1D_Pendulum_c0`` / ``1D_Pendulum_c05``) up to a cosmetic ``Pk = -Hw``
  variable rename; ``LNO1d`` differs only in whether the 1-D coordinate grid
  is appended (``fc0`` input 1 vs 2) and the activation (``sin`` for Duffing /
  Pendulum, ``tanh`` for Lorenz). The three distinct configurations are each
  parity-checked here (Duffing: no grid + sin; Pendulum: grid + sin; Lorenz:
  grid + tanh), with ``1D_Duffing_c0`` as the canonical oracle.
* **2-D** -- ``PR2d`` / ``LNO2d`` of ``2D_Beam/main.py`` (byte-identical across
  the three variant-1 folders ``2D_Beam`` / ``2D_Diffusion`` /
  ``2D_Reac_diffusion``; ``2D_Burger`` is variant 2 and excluded). The Laplace
  transform runs along the location (X) and time (Y) axes.

Upstream is a training *script* (importing it would run data loading and the
training loop), so the reference classes are executed from their literal
source via ``ast`` -- only the ``ClassDef`` nodes are compiled and exec'd, in
a namespace holding ``torch`` / ``nn`` / ``F`` / ``Parameter`` / ``numpy``.
The sibling modules the scripts import (``utilities3.py``, ``Adam.py``,
``AE.py``) are shimmed into ``sys.modules`` (real files loaded when their
dependencies are present, stub modules otherwise); the extracted classes do
not reference them. ``PR.forward`` reads the 1-D time grid from the module
global ``grid_x_train``, ``PR2d.forward`` reads ``T`` / ``X`` from the module
globals, ``PR3d.forward`` reads ``T`` / ``X`` / ``Y``, and all call
``.cuda()`` on them, so this script sets those globals to CPU
``linspace(0, 1, n)`` tensors and patches ``torch.Tensor.cuda`` to the
identity for the reference forward (CPU-only discipline).

Parameterization mapping (upstream -> foundax) is one-to-one:

* 3-D: ``LNO3d.fc0`` (``Linear(4, width)``) -> ``LNO3d.fc0``
  (``Linear(in_channels + 3, width)``); ``conv{i}.weights_pole{1,2,3}`` /
  ``weights_residue`` -> ``convs[i].pole{1,2,3}`` / ``convs[i].residue``;
  ``w{i}`` -> ``ws[i]``; ``fc1`` / ``fc2`` -> ``fc1`` / ``fc2``; ``norm``
  (statistics-only) -> ``norm``.
* 1-D: ``LNO1d.fc0`` (``Linear(1, width)``, or ``Linear(2, width)`` for the
  grid variants) -> ``LNO1d.fc0`` (``Linear(in_channels + use_grid, width)``);
  ``conv0.weights_pole`` / ``weights_residue`` -> ``conv0.pole`` /
  ``conv0.residue``; ``w0`` (``Conv1d(width, width, 1)``) -> ``w0``
  (``eqx.nn.Conv1d``, identical PyTorch weight layout); ``fc1`` / ``fc2`` ->
  ``fc1`` / ``fc2``. No instance norm in the 1-D operator.
* 2-D: ``LNO2d.fc0`` (``Linear(3, width)``: 1 input + 2 grid channels) ->
  ``LNO2d.fc0``; ``conv0.weights_pole1`` / ``weights_pole2`` /
  ``weights_residue`` -> ``conv0.pole1`` / ``conv0.pole2`` / ``conv0.residue``;
  ``w0`` (``Conv2d(width, width, 1)``) -> ``w0``; ``norm`` (``InstanceNorm2d``,
  affine=False, statistics-only) -> ``norm``; ``fc1`` / ``fc2`` -> ``fc1`` /
  ``fc2``. Note the 2-D variant uses ``Pk = +Hw`` (positive) for the transient
  residues, unlike the 1-D/3-D variants' ``-Hw``.

The grids are identical on both sides: the reference computes its grids from
the batch input shape (``get_grid``) and its module globals, and foundax
computes the same ``linspace(0, 1, n)`` grids from the input shape, so the
parity holds for any input shape with ``n >= 2`` per axis.

Usage::
    python scripts/compare_lno.py --lno-root og_repos/Laplace-Neural-Operator
"""

from __future__ import annotations

import argparse
import ast
import importlib
import os
import sys
import types
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np

# CPU-only discipline, pinned *before* any jax/torch import so the parity run
# is environment-independent (the swarm reruns the check command verbatim, with
# no CUDA_VISIBLE_DEVICES set): without this JAX would grab a shared GPU and
# OOM, and GPU float32 accumulation would lift the parity noise floor.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "10")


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
    lno_dir = lno_root / "3D_shallow"
    src = lno_dir / "LNO.py"
    if not src.exists():
        raise FileNotFoundError(f"upstream LNO.py not found at {src}")
    ns = _exec_classes(src, ("PR3d", "LNO3d"))
    return ns["PR3d"], ns["LNO3d"], ns


def _exec_classes(src: Path, class_names) -> dict:
    """Compile and exec the literal ``ClassDef`` nodes of ``class_names`` from ``src``.

    Returns the exec namespace ``ns`` (a dict holding ``torch`` / ``nn`` /
    ``F`` / ``Parameter`` / ``numpy`` / ``partial`` / ``time``); each class is
    also stored under its own name. The caller sets any module globals the
    reference ``forward`` reads (e.g. ``grid_x_train``, ``T``, ``X``) into the
    returned namespace before running it.
    """
    import torch
    import time as _time

    _shim_siblings(src.parent)
    tree = ast.parse(src.read_text())
    ns = {
        "torch": torch,
        "np": np,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "Parameter": torch.nn.Parameter,
        "partial": partial,
        "time": _time,
    }
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in class_names:
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, str(src), "exec"), ns)
    return ns


def _load_upstream_1d(lno_root: Path, folder: str = "1D_Duffing_c0"):
    """Exec the literal source of upstream ``PR`` and ``LNO1d`` from a 1-D main.py.

    The 1-D problem scripts embed the classes in their ``main.py``; all six
    folders carry the same ``PR`` (up to a cosmetic ``Pk = -Hw`` rename) and
    ``LNO1d`` (differing only in ``use_grid`` / ``activation``). Returns
    ``(PR, LNO1d, ns)``; set ``ns["grid_x_train"]`` to the 1-D time grid
    (length T) before the reference forward.
    """
    src = lno_root / folder / "main.py"
    if not src.exists():
        raise FileNotFoundError(f"upstream main.py not found at {src}")
    ns = _exec_classes(src, ("PR", "LNO1d"))
    return ns["PR"], ns["LNO1d"], ns


def _load_upstream_2d(lno_root: Path, folder: str = "2D_Beam"):
    """Exec the literal source of upstream ``PR2d`` and ``LNO2d`` (variant 1).

    ``PR2d`` / ``LNO2d`` are byte-identical across the three variant-1 2-D
    folders (``2D_Beam``, ``2D_Diffusion``, ``2D_Reac_diffusion``); ``2D_Beam``
    is canonical. Returns ``(PR2d, LNO2d, ns)``; set ``ns["T"]`` (time grid,
    length Y) and ``ns["X"]`` (location grid, length X) before the forward.
    """
    src = lno_root / folder / "main.py"
    if not src.exists():
        raise FileNotFoundError(f"upstream main.py not found at {src}")
    ns = _exec_classes(src, ("PR2d", "LNO2d"))
    return ns["PR2d"], ns["LNO2d"], ns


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
    """Copy every trainable tensor of the upstream 3-D model into the foundax model."""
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


def _transfer_weights_1d(eqx_model, pt_model):
    """Copy every trainable tensor of the upstream 1-D model into the foundax model."""
    eqx_model = copy_linear(eqx_model, [("fc0", None)], pt_model.fc0)
    pt_conv = pt_model.conv0
    eqx_model = _copy_complex_param(
        eqx_model, [("conv0", None)], "pole", pt_conv.weights_pole
    )
    eqx_model = _copy_complex_param(
        eqx_model, [("conv0", None)], "residue", pt_conv.weights_residue
    )
    pt_w = pt_model.w0
    # eqx.nn.Conv1d uses the PyTorch weight layout (out, in, k) — direct copy;
    # its bias is stored (out, 1), so the flat PyTorch bias is reshaped.
    eqx_model = set_eqx_array(
        eqx_model, [("w0", None), ("weight", None)], pt_w.weight.detach().cpu().numpy()
    )
    bias = pt_w.bias.detach().cpu().numpy()
    eqx_model = set_eqx_array(
        eqx_model, [("w0", None), ("bias", None)], bias.reshape(bias.shape[0], 1)
    )
    eqx_model = copy_linear(eqx_model, [("fc1", None)], pt_model.fc1)
    eqx_model = copy_linear(eqx_model, [("fc2", None)], pt_model.fc2)
    return eqx_model


def _transfer_weights_2d(eqx_model, pt_model):
    """Copy every trainable tensor of the upstream 2-D model into the foundax model."""
    eqx_model = copy_linear(eqx_model, [("fc0", None)], pt_model.fc0)
    pt_conv = pt_model.conv0
    eqx_model = _copy_complex_param(
        eqx_model, [("conv0", None)], "pole1", pt_conv.weights_pole1
    )
    eqx_model = _copy_complex_param(
        eqx_model, [("conv0", None)], "pole2", pt_conv.weights_pole2
    )
    eqx_model = _copy_complex_param(
        eqx_model, [("conv0", None)], "residue", pt_conv.weights_residue
    )
    pt_w = pt_model.w0
    # eqx.nn.Conv2d uses the PyTorch weight layout (out, in, kH, kW) — direct copy;
    # its bias is stored (out, 1, 1), so the flat PyTorch bias is reshaped.
    eqx_model = set_eqx_array(
        eqx_model, [("w0", None), ("weight", None)], pt_w.weight.detach().cpu().numpy()
    )
    bias = pt_w.bias.detach().cpu().numpy()
    eqx_model = set_eqx_array(
        eqx_model, [("w0", None), ("bias", None)], bias.reshape(bias.shape[0], 1, 1)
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


def compare_case_1d(
    lno_root: Path,
    seed: int,
    width: int,
    modes1: int,
    T: int,
    folder: str = "1D_Duffing_c0",
    *,
    use_grid: bool = False,
    activation: str = "sin",
) -> bool:
    import torch
    import jax
    from foundax.architectures.lno import LNO1d

    PR, LNO1d_up, ns = _load_upstream_1d(lno_root, folder)

    # upstream time grid, read as a module global inside PR.forward
    ns["grid_x_train"] = torch.linspace(0, 1, T)

    torch.manual_seed(seed)
    pt_model = LNO1d_up(width, modes1).eval()

    eqx_model = LNO1d(
        in_channels=1,
        width=width,
        modes1=modes1,
        out_channels=1,
        hidden=128,
        use_grid=use_grid,
        activation=activation,
        key=jax.random.PRNGKey(seed),
    )
    eqx_model = _transfer_weights_1d(eqx_model, pt_model)

    x_t = torch.randn(1, T, 1, dtype=torch.float32)  # (B, T, C)
    x_j = x_t[0].numpy()  # (T, C), identical values
    with torch.no_grad(), _cuda_identity():
        pt_out = pt_model(x_t)[0].detach().cpu().numpy()  # (T, 1)
    eqx_out = eqx_model(x_j)
    label = f"LNO1d[{folder}{',grid' if use_grid else ''},{activation}]"
    return compare_arrays(label, pt_out, eqx_out, atol=2e-4, rtol=0.0)


def compare_case_2d(
    lno_root: Path, seed: int, width: int, modes, shape, folder: str = "2D_Beam"
) -> bool:
    import torch
    import jax
    from foundax.architectures.lno import LNO2d

    PR2d, LNO2d_up, ns = _load_upstream_2d(lno_root, folder)
    X, Y = shape
    m1, m2 = modes

    # upstream grids, read as globals inside PR2d.forward (tx = time, ty = location)
    ns["T"] = torch.linspace(0, 1, Y).reshape(1, Y)
    ns["X"] = torch.linspace(0, 1, X).reshape(1, X)

    torch.manual_seed(seed)
    pt_model = LNO2d_up(width, m1, m2).eval()

    eqx_model = LNO2d(
        in_channels=1,
        width=width,
        modes1=m1,
        modes2=m2,
        out_channels=1,
        hidden=128,
        key=jax.random.PRNGKey(seed),
    )
    eqx_model = _transfer_weights_2d(eqx_model, pt_model)

    x_t = torch.randn(1, X, Y, 1, dtype=torch.float32)  # (B, X, Y, C)
    x_j = x_t[0].numpy()  # (X, Y, C), identical values
    with torch.no_grad(), _cuda_identity():
        pt_out = pt_model(x_t)[0].detach().cpu().numpy()  # (X, Y, 1)
    eqx_out = eqx_model(x_j)
    return compare_arrays(f"LNO2d[{folder}]", pt_out, eqx_out, atol=2e-4, rtol=0.0)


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
        "LNO: qianyingcao/Laplace-Neural-Operator (3D_shallow + 1D/2D variants 1) vs foundax Equinox port"
    )
    print(f"  reference: {args.lno_root}")
    print(f"  seed:      {args.seed}")
    print("=" * 70)
    ok = []
    # 3-D shallow-water (existing)
    cases3d = [
        (8, (2, 2, 2), (8, 8, 8)),
        (4, (3, 2, 2), (10, 6, 8)),
    ]
    for i, (width, modes, shape) in enumerate(cases3d):
        ok.append(compare_case(args.lno_root, args.seed + i, width, modes, shape))
    # 1-D ODE variants: Duffing (canonical, no grid, sin), Pendulum (grid, sin),
    # Lorenz (grid, tanh) — the three distinct LNO1d configurations across folders.
    cases1d = [
        dict(folder="1D_Duffing_c0", width=4, modes1=16, T=64),
        dict(
            folder="1D_Pendulum_c0",
            width=4,
            modes1=16,
            T=64,
            use_grid=True,
            activation="sin",
        ),
        dict(
            folder="1D_Lorenz_rho5",
            width=4,
            modes1=16,
            T=64,
            use_grid=True,
            activation="tanh",
        ),
        dict(folder="1D_Duffing_c05", width=8, modes1=8, T=48),
    ]
    base = args.seed + len(cases3d)
    for i, kw in enumerate(cases1d):
        ok.append(compare_case_1d(args.lno_root, base + i, **kw))
    # 2-D beam (canonical variant-1 oracle)
    cases2d = [
        (16, (4, 4), (16, 16)),
        (8, (3, 2), (12, 10)),
    ]
    base2 = base + len(cases1d)
    for i, (width, modes, shape) in enumerate(cases2d):
        ok.append(compare_case_2d(args.lno_root, base2 + i, width, modes, shape))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

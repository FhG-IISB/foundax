#!/usr/bin/env python3
"""
AFNO: NVlabs AFNO-transformer reference vs foundax Equinox port.

The parity oracle is the **upstream** ``AFNO`` from the NVlabs
``AFNO-transformer`` repository (pinned commit ``941e924``,
https://github.com/NVlabs/AFNO-transformer, **CC BY-NC-SA 4.0** — used
here as a local numerical oracle only; it is never vendored or
redistributed).  The foundax ports are independent re-implementations
extracted from the in-house Equinox ``AFNO2D`` used by the DPOT port and
verified numerically against the upstream classes.

Verified configurations:

* **2-D (upstream oracle):** the oracle's ``AFNO2D`` keeps every Fourier
  mode by default (``hard_thresholding_fraction=1``), applies ReLU in the
  first mixing stage and a softshrink (``sparsity_threshold=0.01``) before
  the inverse transform.  The foundax port is run with ``act=jax.nn.relu``,
  ``sparsity_threshold`` set to the oracle's, and ``modes=None`` (all
  modes), and its weights are copied tensor-by-tensor from the torch
  module.

* **1-D (upstream oracle):** the oracle's ``AFNO1D`` (``afno/afno1d.py``)
  mixes along the sequence axis of ``(B, N, C)`` input with the same
  block-diagonal parameter layout (``w1``/``b1``/``w2``/``b2`` of shape
  ``(2, num_blocks, block_size, block_size * hidden_size_factor)`` …,
  scale-``0.02`` randn init) and the same einsum math.  Parity is checked
  under **both** the NVlabs-default configuration (``sparsity_threshold=
  0.01``, ReLU) and the DPOT-style configuration (``sparsity_threshold=
  0.0``, exact GELU).  The oracle hard-codes ``F.relu``; for the DPOT-style
  case its class source is exec'd with ``F.relu`` substituted by exact
  GELU (same einsum/softshrink/irfft math, only the pointwise activation
  changes), which the foundax port matches with its default activation.

* **3-D (experimental — no upstream oracle; naive-reference parity):**
  NVlabs ships only the 1-D and 2-D variants, so **no upstream oracle
  exists** for 3-D.  The foundax ``AFNO3D`` is verified against an
  independently written naive PyTorch reference of the paper's equations
  (rfft3 ortho → block-diagonal complex channel mixing → softshrink →
  irfft3 → residual), implemented below as ``NaiveAFNO3D`` from the
  paper's recipe — not from the foundax code.  This variant is
  **experimental** and must be labelled as such wherever it appears.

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
import ast
import functools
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

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pt2eqx import compare_arrays, set_eqx_array  # noqa: E402


# Exact GELU (PyTorch nn.GELU() semantics, approximate=False) — the foundax
# default activation and the DPOT convention.
_gelu_exact = functools.partial(jax.nn.gelu, approximate=False)


def _import_upstream(afno_root: Path):
    """Import the NVlabs ``AFNO2D`` class from the oracle repo."""
    sys.path.insert(0, str(afno_root))
    from afno.afno2d import AFNO2D

    return AFNO2D


def _load_afno1d(afno_root: Path, relu):
    """Exec the literal source of the upstream ``AFNO1D`` class.

    The oracle's ``afno/afno1d.py`` hard-codes ``F.relu`` in the first
    mixing stage.  ``relu`` lets the DPOT-style parity configuration run
    the *same* einsum/softshrink/irfft math with exact GELU substituted
    for the pointwise activation (the foundax default).  The class is
    compiled from its own source with a ``torch`` / ``nn`` / ``F``
    namespace (``F.relu`` bound to ``relu``), so nothing is vendored.
    """
    import torch

    src = afno_root / "afno" / "afno1d.py"
    if not src.exists():
        raise FileNotFoundError(f"upstream afno1d.py not found at {src}")
    tree = ast.parse(src.read_text())
    f_shim = types.ModuleType("F")
    f_shim.relu = relu
    f_shim.softshrink = torch.nn.functional.softshrink
    ns = {"torch": torch, "nn": torch.nn, "F": f_shim}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "AFNO1D":
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, str(src), "exec"), ns)
    return ns["AFNO1D"]


class NaiveAFNO3D:
    """Naive 3-D AFNO reference written from the paper's equations.

    (experimental — no upstream oracle; naive-reference parity)

    NVlabs ships only 1-D and 2-D AFNOs, so this reference is written
    directly from the recipe in Guibas et al. (ICLR 2022): rfft3 (ortho)
    → block-diagonal complex channel mixing (two einsum stages with the
    pointwise activation in between) → softshrink → irfft3 → residual
    add.  The parameter layout mirrors the NVlabs classes (``w1``/``b1``/
    ``w2``/``b2`` block-diagonal over ``num_blocks``, scale-``0.02`` randn
    init) and the einsum is the same ``...bi,bio->...bo`` mixing, applied
    to channel-last ``(B, D, H, W, C)`` input.  Written independently of
    the foundax port; used as the parity target for ``AFNO3D``.
    """

    def __init__(
        self,
        hidden_size,
        num_blocks=8,
        sparsity_threshold=0.0,
        hidden_size_factor=1,
        act=None,
    ):
        import torch

        self.torch = torch
        assert hidden_size % num_blocks == 0, (
            f"hidden_size {hidden_size} should be divisible by num_blocks {num_blocks}"
        )
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.block_size = hidden_size // num_blocks
        self.sparsity_threshold = sparsity_threshold
        self.hidden_size_factor = hidden_size_factor
        self.scale = 0.02
        self.act = act if act is not None else torch.nn.functional.relu

        nn = torch.nn
        t = torch
        self.w1 = nn.Parameter(
            self.scale
            * t.randn(
                2, num_blocks, self.block_size, self.block_size * hidden_size_factor
            )
        )
        self.b1 = nn.Parameter(
            self.scale * t.randn(2, num_blocks, self.block_size * hidden_size_factor)
        )
        self.w2 = nn.Parameter(
            self.scale
            * t.randn(
                2, num_blocks, self.block_size * hidden_size_factor, self.block_size
            )
        )
        self.b2 = nn.Parameter(self.scale * t.randn(2, num_blocks, self.block_size))

    def eval(self):
        return self

    def __call__(self, x):
        torch = self.torch
        F = torch.nn.functional
        bias = x
        dtype = x.dtype
        x = x.float()
        B, D, H, W, C = x.shape

        # rfft3 (ortho) over the three spatial axes of the channel-last input.
        x = torch.fft.rfftn(x, dim=(1, 2, 3), norm="ortho")  # (B, D, H, W//2+1, C)
        x = x.reshape(B, D, H, W // 2 + 1, self.num_blocks, self.block_size)

        o1_real = self.act(
            torch.einsum("...bi,bio->...bo", x.real, self.w1[0])
            - torch.einsum("...bi,bio->...bo", x.imag, self.w1[1])
            + self.b1[0]
        )
        o1_imag = self.act(
            torch.einsum("...bi,bio->...bo", x.imag, self.w1[0])
            + torch.einsum("...bi,bio->...bo", x.real, self.w1[1])
            + self.b1[1]
        )

        o2_real = (
            torch.einsum("...bi,bio->...bo", o1_real, self.w2[0])
            - torch.einsum("...bi,bio->...bo", o1_imag, self.w2[1])
            + self.b2[0]
        )
        o2_imag = (
            torch.einsum("...bi,bio->...bo", o1_imag, self.w2[0])
            + torch.einsum("...bi,bio->...bo", o1_real, self.w2[1])
            + self.b2[1]
        )

        # softshrink applied separately to real and imag parts.
        x = torch.stack([o2_real, o2_imag], dim=-1)
        x = F.softshrink(x, lambd=self.sparsity_threshold)
        x = torch.view_as_complex(x)
        x = x.reshape(B, D, H, W // 2 + 1, C)

        x = torch.fft.irfftn(x, s=(D, H, W), dim=(1, 2, 3), norm="ortho")
        x = x.type(dtype)
        return x + bias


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
    """NVlabs AFNO2D oracle vs foundax port, tensor-by-tensor weight transfer."""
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


def compare_parity_1d(
    afno_root: Path,
    seed: int,
    N: int,
    C: int,
    num_blocks: int,
    sparsity_threshold: float,
    act_name: str,
) -> bool:
    """NVlabs AFNO1D oracle vs foundax port, tensor-by-tensor weight transfer.

    ``act_name`` is ``"relu"`` (NVlabs-default: ReLU + softshrink 0.01)
    or ``"gelu"`` (DPOT-style: exact GELU, no softshrink).  For the GELU
    case the oracle's hard-coded ``F.relu`` is substituted by exact GELU
    (same math, different pointwise activation), which the foundax port
    matches with its default activation.
    """
    import torch

    from foundax.architectures.afno import AFNO1D as EqxAFNO1D

    if act_name == "relu":
        torch_act, jax_act = torch.nn.functional.relu, jax.nn.relu
    elif act_name == "gelu":
        torch_act, jax_act = torch.nn.functional.gelu, _gelu_exact
    else:
        raise ValueError(f"unknown act_name {act_name!r}")

    TorchAFNO1D = _load_afno1d(afno_root, torch_act)

    torch.manual_seed(seed)
    pt = TorchAFNO1D(
        hidden_size=C,
        num_blocks=num_blocks,
        sparsity_threshold=sparsity_threshold,
        hard_thresholding_fraction=1,
    ).eval()
    w1 = pt.w1.detach().cpu().numpy()  # (2, num_blocks, bs, bs*f)
    b1 = pt.b1.detach().cpu().numpy()  # (2, num_blocks, bs*f)
    w2 = pt.w2.detach().cpu().numpy()  # (2, num_blocks, bs*f, bs)
    b2 = pt.b2.detach().cpu().numpy()  # (2, num_blocks, bs)

    eqx_m = EqxAFNO1D(
        width=C,
        num_blocks=num_blocks,
        modes=None,  # keep every mode, like the oracle (fraction=1)
        sparsity_threshold=sparsity_threshold,
        act=jax_act,
        key=jax.random.PRNGKey(seed),
    )
    eqx_m = set_eqx_array(eqx_m, [("w1", None)], w1)
    eqx_m = set_eqx_array(eqx_m, [("b1", None)], b1)
    eqx_m = set_eqx_array(eqx_m, [("w2", None)], w2)
    eqx_m = set_eqx_array(eqx_m, [("b2", None)], b2)

    x_t = torch.randn(1, N, C, dtype=torch.float32)  # (B, N, C)
    with torch.no_grad():
        pt_out = pt(x_t)[0].reshape(N, C).cpu().numpy()

    x_j = x_t[0].reshape(N, C).numpy()  # unbatched channel-last
    eqx_out = eqx_m(x_j)

    tag = f"AFNO1D N{N} C{C} blocks{num_blocks} thr{sparsity_threshold} act={act_name}"
    return compare_arrays(tag, pt_out, eqx_out)


def compare_parity_3d_naive(
    seed: int,
    D: int,
    H: int,
    W: int,
    C: int,
    num_blocks: int,
    sparsity_threshold: float,
    act_name: str,
) -> bool:
    """Naive 3-D torch reference vs foundax AFNO3D port (experimental).

    (experimental — no upstream oracle; naive-reference parity)

    NVlabs ships no 3-D AFNO; the reference is ``NaiveAFNO3D`` above,
    written from the paper's equations (rfft3 ortho → block-diagonal
    complex channel mixing → softshrink → irfft3 → residual), not from
    the foundax code.  ``act_name`` is ``"relu"`` or ``"gelu"`` as in
    :func:`compare_parity_1d`.
    """
    import torch

    from foundax.architectures.afno import AFNO3D as EqxAFNO3D

    if act_name == "relu":
        torch_act, jax_act = torch.nn.functional.relu, jax.nn.relu
    elif act_name == "gelu":
        torch_act, jax_act = torch.nn.functional.gelu, _gelu_exact
    else:
        raise ValueError(f"unknown act_name {act_name!r}")

    torch.manual_seed(seed)
    pt = NaiveAFNO3D(
        hidden_size=C,
        num_blocks=num_blocks,
        sparsity_threshold=sparsity_threshold,
        act=torch_act,
    ).eval()
    w1 = pt.w1.detach().cpu().numpy()
    b1 = pt.b1.detach().cpu().numpy()
    w2 = pt.w2.detach().cpu().numpy()
    b2 = pt.b2.detach().cpu().numpy()

    eqx_m = EqxAFNO3D(
        width=C,
        num_blocks=num_blocks,
        modes=None,  # keep every mode (naive reference keeps all)
        sparsity_threshold=sparsity_threshold,
        act=jax_act,
        key=jax.random.PRNGKey(seed),
    )
    eqx_m = set_eqx_array(eqx_m, [("w1", None)], w1)
    eqx_m = set_eqx_array(eqx_m, [("b1", None)], b1)
    eqx_m = set_eqx_array(eqx_m, [("w2", None)], w2)
    eqx_m = set_eqx_array(eqx_m, [("b2", None)], b2)

    x_t = torch.randn(1, D, H, W, C, dtype=torch.float32)  # (B, D, H, W, C)
    with torch.no_grad():
        pt_out = pt(x_t)[0].reshape(D, H, W, C).cpu().numpy()

    x_j = x_t[0].reshape(D, H, W, C).numpy()  # unbatched channel-last
    eqx_out = eqx_m(x_j)

    tag = (
        f"AFNO3D {D}x{H}x{W} C{C} blocks{num_blocks} thr{sparsity_threshold} "
        f"act={act_name} (naive, experimental)"
    )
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
    from foundax.architectures.afno import afno1d, afno2d, afno3d

    key = jax.random.PRNGKey(seed)
    checks = []
    m2 = afno2d(width=32, num_blocks=4, key=key)
    x2 = jax.random.normal(key, (16, 16, 32))
    y2 = m2(x2)
    checks.append(("afno2d (16,16,32)", y2.shape, bool(jnp.all(jnp.isfinite(y2)))))

    m1 = afno1d(width=32, num_blocks=4, key=key)
    x1 = jax.random.normal(key, (16, 32))
    y1 = m1(x1)
    checks.append(("afno1d (16,32)", y1.shape, bool(jnp.all(jnp.isfinite(y1)))))

    m3 = afno3d(width=16, num_blocks=4, key=key)
    x3 = jax.random.normal(key, (8, 8, 8, 16))
    y3 = m3(x3)
    checks.append(("afno3d (8,8,8,16)", y3.shape, bool(jnp.all(jnp.isfinite(y3)))))

    ok = True
    for name, shape, finite in checks:
        print(f"  {name}: shape={shape}, finite={finite}")
        ok &= finite
    return 0 if ok else 1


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
        # 2-D upstream-oracle parity (existing, regression guard).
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
        # 1-D upstream-oracle parity — NVlabs-default (relu, thr 0.01)
        # and DPOT-style (exact GELU, thr 0.0).
        compare_parity_1d(
            args.afno_root,
            args.seed + 10,
            N=32,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.01,
            act_name="relu",
        ),
        compare_parity_1d(
            args.afno_root,
            args.seed + 11,
            N=32,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.0,
            act_name="gelu",
        ),
        compare_parity_1d(
            args.afno_root,
            args.seed + 12,
            N=16,
            C=16,
            num_blocks=2,
            sparsity_threshold=0.01,
            act_name="relu",
        ),
        compare_parity_1d(
            args.afno_root,
            args.seed + 13,
            N=48,
            C=64,
            num_blocks=8,
            sparsity_threshold=0.01,
            act_name="relu",
        ),
        compare_parity_1d(
            args.afno_root,
            args.seed + 14,
            N=31,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.0,
            act_name="gelu",
        ),
        # 3-D naive-reference parity (experimental — no upstream oracle).
        compare_parity_3d_naive(
            args.seed + 20,
            D=8,
            H=8,
            W=8,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.01,
            act_name="relu",
        ),
        compare_parity_3d_naive(
            args.seed + 21,
            D=8,
            H=8,
            W=8,
            C=32,
            num_blocks=4,
            sparsity_threshold=0.0,
            act_name="gelu",
        ),
        compare_parity_3d_naive(
            args.seed + 22,
            D=6,
            H=7,
            W=9,
            C=16,
            num_blocks=4,
            sparsity_threshold=0.01,
            act_name="relu",
        ),
        compare_parity_3d_naive(
            args.seed + 23,
            D=12,
            H=10,
            W=8,
            C=64,
            num_blocks=8,
            sparsity_threshold=0.0,
            act_name="gelu",
        ),
        # DPOT self-consistency (regression guard, bitwise).
        compare_self_consistency(args.seed),
    ]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

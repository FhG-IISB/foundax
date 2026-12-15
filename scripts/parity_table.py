#!/usr/bin/env python3
"""
Run every per-architecture parity compare script, parse the [PASS]/[FAIL]
lines, and emit a Markdown table summarising:

    | Architecture | Test | Input → Output | Max abs diff | Rel L2 |

Used to keep ``docs/architectures.md`` honest about what's tested and at
what tolerance. Run after any change to a ``scripts/compare_<name>.py``.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Architecture → (compare script, fixed input-shape per test name).
# Input shapes are looked up by test-name prefix below.
ARCHITECTURES = [
    ("Transolver", "compare_transolver.py", "thuml/Transolver"),
    ("SFNO", "compare_sfno.py", "NVIDIA/torch-harmonics"),
    ("FFNO", "compare_ffno.py", "alasdairtran/fourierflow"),
    ("FNO", "compare_fno.py", "neuraloperator/neuraloperator"),
    ("WNO", "compare_wno.py", "TapasTripura/WNO (structural only)"),
    ("DiT", "compare_dit.py", "facebookresearch/DiT"),
    ("GNOT", "compare_gnot.py", "HaoZhongkai/GNOT"),
    ("GAOT", "compare_gaot.py", "camlab-ethz/GAOT"),
    ("UNO", "compare_uno.py", "neuraloperator/neuraloperator"),
    ("LNO", "compare_lno.py", "qianyingcao/Laplace-Neural-Operator"),
    ("AFNO", "compare_afno.py", "NVlabs/AFNO-transformer"),
    ("PDE-Refiner", "compare_pderefiner.py", "microsoft/pdearena"),
]

# Map test-name (or substring) to (input shape string, kind-of-input).
# "Input" here is the shape the user-facing model accepts, NOT internal
# PT layout. For multi-input models we show both.
INPUT_SHAPES = {
    "Transolver Irregular": "(64, 2) coords + (64, 1) func",
    "Transolver Structured2D": "(16, 16, 2) coords + (16, 16, 1) func",
    "SHT forward": "(32, 64) lat-lon",
    "SHT inverse": "(8, 8) spectral",
    "SphericalConv2d": "(32, 64, 2)",
    "SFNO2d full": "(16, 32, 3)",
    "FactorizedSpectralConv2d": "(16, 16, 8)",
    "FactorizedSpectralConv3d": "(8, 10, 12, 6)",
    "SpectralConv1d": "(32, 4)",
    "SpectralConv2d": "(16, 20, 3)",
    "SpectralConv3d": "(12, 14, 16, 3)",
    "WNO1d structural": "(32, 2)",
    "WNO2d structural": "(32, 32, 2)",
    "WNO3d gradient-flow": "(16, 16, 16, 1)",
    "DiTBlock (upstream conv.)": "(16, 32) tokens + (32,) cond",
    "LinearAttention": "(1, 12, 32)",
    "LinearCrossAttention": "(1, 10, 32) query + 2×(1, 16, 32) branches",
    "CrossAttentionBlock": "(1, 10, 32) query + 2×(1, 16, 32) branches",
    # GAOT — all 7 variants share the same toy I/O shape
    "(a) linear / no attn / no geoembed": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    "(b) linear / cosine attn / no geoembed": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    "(c1) linear / dot_product attn / no geoembed": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    "(c2) linear / cosine attn / geoembed=statistical": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    "(c) linear / dot_product attn / geoembed=statistical": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    "(d) linear / cosine attn / geoembed=pointnet/mean": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    "(e) linear / cosine attn / geoembed=statistical / 5 layers": "(40, 2) phys / 8×8 latent / 20 query (vmap B=3)",
    # UNO — U-shaped spectral operator (Rahman et al.)
    "UNO1d": "(24, 2)",
    "UNO2d": "(16, 16, 2)",
    "UNO3d": "(12, 12, 12, 2)",
    # LNO — Laplace operator (variant 1), 3-D shallow-water + 1-D ODE + 2-D beam
    "LNO3d": "(8, 8, 8, 1)",
    "LNO1d[1D_Duffing_c0,sin]": "(64, 1)",
    "LNO1d[1D_Pendulum_c0,grid,sin]": "(64, 1) + grid",
    "LNO1d[1D_Lorenz_rho5,grid,tanh]": "(64, 1) + grid",
    "LNO1d[1D_Duffing_c05,sin]": "(48, 1)",
    "LNO2d[2D_Beam]": "(16, 16, 1)",
    # AFNO — 1-D/2-D upstream-oracle parity; 3-D naive-reference (experimental)
    "AFNO2D self-consistency (vs jax_dpot)": "(16, 16, 32)",
    "AFNO2D 16x16 C32 blocks4 thr0.01": "(16, 16, 32)",
    "AFNO2D 16x16 C32 blocks4 thr0.0": "(16, 16, 32)",
    "AFNO2D 15x17 C16 blocks4 thr0.01": "(15, 17, 16)",
    "AFNO2D 32x24 C64 blocks8 thr0.01": "(32, 24, 64)",
    "AFNO2D 8x8 C16 blocks2 thr0.01": "(8, 8, 16)",
    "AFNO1D N32 C32 blocks4 thr0.01 act=relu": "(32, 32)",
    "AFNO1D N32 C32 blocks4 thr0.0 act=gelu": "(32, 32)",
    "AFNO1D N16 C16 blocks2 thr0.01 act=relu": "(16, 16)",
    "AFNO1D N48 C64 blocks8 thr0.01 act=relu": "(48, 64)",
    "AFNO1D N31 C32 blocks4 thr0.0 act=gelu": "(31, 32)",
    "AFNO3D 8x8x8 C32 blocks4 thr0.01 act=relu (naive, experimental)": "(8, 8, 8, 32)",
    "AFNO3D 8x8x8 C32 blocks4 thr0.0 act=gelu (naive, experimental)": "(8, 8, 8, 32)",
    "AFNO3D 6x7x9 C16 blocks4 thr0.01 act=relu (naive, experimental)": "(6, 7, 9, 16)",
    "AFNO3D 12x10x8 C64 blocks8 thr0.0 act=gelu (naive, experimental)": "(12, 10, 8, 64)",
    # PDE-Refiner — conditioned U-Net denoiser; 2-D/1-D oracle, 3-D naive (experimental)
    "PDERefiner denoise h16 16x16 t=2": "(2, 16, 16, 1) + t, z",
    "PDERefiner denoise h32 16x16 t=0": "(2, 16, 16, 1) + t, z",
    "PDERefiner denoise h8 8x8 t=3": "(2, 8, 8, 1) + t, z",
    "PDERefiner rollout h8 8x8": "(1, 8, 8, 1) history + noise (3 steps)",
    "PDERefiner denoise h64 128 t=2": "(2, 128, 1) + t, z (scalar_2)",
    "PDERefiner denoise h64 64 t=0": "(2, 64, 1) + t, z (scalar_2)",
    "PDERefiner denoise h8 64 t=3": "(2, 64, 1) + t, z",
    "PDERefiner denoise h8 64 t=1": "(2, 64, 1) + t, z (mid_attn)",
    "PDERefiner rollout h8 64": "(1, 64, 1) history + noise (3 steps)",
    "PDERefiner denoise h8 8x8x8 t=2 (naive, experimental)": "(2, 8, 8, 8, 1) + t, z",
    "PDERefiner denoise h16 8x8x8 t=0 (naive, experimental)": "(2, 8, 8, 8, 1) + t, z",
    "PDERefiner rollout h8 8x8x8 (naive, experimental)": "(1, 8, 8, 8, 1) history + noise (3 steps)",
}

LINE_RE = re.compile(
    r"\[(?P<status>PASS|FAIL)\]\s+(?P<name>.+?)\s+shape=\((?P<shape>[^)]+)\)"
    r"(?:\s+max_abs=(?P<maxabs>[\d.e+-]+))?"
    r"(?:\s+mean_abs=(?P<meanabs>[\d.e+-]+))?"
    r"(?:\s+rel_l2=(?P<rel>[\d.e+-]+))?"
)

# WNO emits a different format because it's structural-only.
LINE_RE_WNO = re.compile(
    r"\[(?P<status>PASS|FAIL)\]\s+(?P<name>WNO[\dD]+ \w+)\s+(?:shape=\((?P<shape>[^)]+)\)\s+)?"
    r"finite="
)


def run_compare(script: Path) -> str:
    cmd = [
        "pixi",
        "run",
        "--environment",
        "dev",
        "python",
        str(script),
    ]
    # Pin CPU in the subprocess environment so the table is generated
    # GPU-independently: without CUDA_VISIBLE_DEVICES='' JAX grabs a shared
    # GPU and the float32 parity diffs of the scripts that do not pin
    # themselves (transolver/sfno/ffno/dit/gnot/gaot) lift past tolerance.
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("OMP_NUM_THREADS", "10")
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False, env=env
    )
    return proc.stdout + proc.stderr


def parse_lines(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = LINE_RE.search(line)
        if m:
            d = m.groupdict()
            d["shape"] = "(" + d["shape"] + ")"
            out.append(d)
            continue
        m = LINE_RE_WNO.search(line)
        if m:
            d = m.groupdict()
            d["shape"] = "(" + d["shape"] + ")" if d["shape"] else "—"
            d.setdefault("maxabs", None)
            d.setdefault("rel", None)
            out.append(d)
    return out


def main():
    print()
    print(
        "| Architecture | Test | Input → Output | Max abs diff | Rel L2 | PyTorch reference |"
    )
    print("|---|---|---|---|---|---|")
    all_pass = True
    for arch, script_name, ref in ARCHITECTURES:
        script = REPO_ROOT / "scripts" / script_name
        out = run_compare(script)
        rows = parse_lines(out)
        if not rows:
            print(f"| {arch} | (no test output parsed) | — | — | — | {ref} |")
            all_pass = False
            continue
        for i, r in enumerate(rows):
            status = r["status"]
            if status != "PASS":
                all_pass = False
            inp = INPUT_SHAPES.get(r["name"].strip(), "?")
            io = f"{inp} → {r['shape']}"
            maxabs = r["maxabs"] or "—"
            rel = r["rel"] or "—"
            arch_cell = arch if i == 0 else ""
            ref_cell = ref if i == 0 else ""
            print(
                f"| {arch_cell} | {r['name'].strip()} | {io} | {maxabs} | {rel} | {ref_cell} |"
            )
    print()
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

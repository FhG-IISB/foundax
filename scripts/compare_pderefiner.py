#!/usr/bin/env python3
"""
PDE-Refiner: Microsoft pdearena reference vs foundax Equinox port.

Parity target: the **conditioned 2-D U-Net denoiser** of PDE-Refiner
(Lippe et al., NeurIPS 2023, arXiv:2308.05732) -- the learned part of
``pdearena.models.pderefiner.PDERefiner``.  Upstream: Microsoft
``pdearena`` pinned at commit ``78a8b03`` (MIT, local numerical oracle
only, never vendored or redistributed).  PDERefiner instantiates its
denoiser from the conditioned registry (``COND_MODEL_REGISTRY``) and
calls it ``model(x_in, time=k*time_multiplier, z=cond)``; the class is
``pdearena.modules.conditioned.twod_unet.Unet`` run with the PDERefiner
configuration ``norm=True, mid_attn=True, use1x1=True`` and
``param_conditioning="scalar"`` (the task-pinned "matching
pdearena.modules.twod_unet.Unet (norm=True, mid_attn=True, use1x1)"
specification, in the conditioned module that the paper actually uses).

The upstream module is loaded with ``importlib`` + ``sys.modules``
shims: the denoiser only needs torch and the light sibling modules
(``activations``, ``condition_utils``, ``fourier_cond``), while the
heavy pdearena machinery (``utils``/``data``/``ema``/``rollout``/
``modules.loss``, ``pytorch_lightning``, ``diffusers``) is stubbed out
(those are imported by ``pdearena.models.pderefiner``, never by the
denoiser itself).

**Zero-module note.**  The upstream denoiser zero-initialises the second
convolution of every residual block (``zero_module``) and the final
output convolution, so a freshly-seeded model maps every input to zero.
To exercise the full computation graph the compare re-seeds exactly
those parameters on the torch side (fixed seed, random normal) *before*
transferring weights; the foundax port keeps the same zero-init default
but receives the re-seeded values in the transfer.  This is documented
in ``foundax/architectures/pderefiner.py``.

**Scheduler.**  The deterministic refinement loop of PDE-Refiner uses
``diffusers==0.17.1`` (pinned by pdearena's ``setup.py``), which is not
in the dev env.  The foundax ``ddpm_step`` re-implements the 0.17.1
``DDPMScheduler.step`` math (``v_prediction``, ``clip_sample=False``,
trained betas ``min_noise_std ** (k / num_refinement_steps)`` with
``min_noise_std=4e-7``, ``num_refinement_steps=3``, timesteps
``[3, 2, 1, 0]``, ``time_multiplier = 1000/3``).  The multi-step
rollout parity below drives both sides with the identical initial noise
and per-step variance noise (fixed seed, transferred tensors) -- the
single-step denoising gate does not involve the scheduler at all and is
the rigorous check.

Usage::

    pixi run -e dev python scripts/compare_pderefiner.py --pderefiner-root og_repos/pdearena
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
import types
from importlib.util import find_spec
from pathlib import Path

# CPU-only discipline, pinned *before* jax/torch import so the parity run is
# environment-independent (the swarm reruns the check command verbatim, with
# no CUDA_VISIBLE_DEVICES set): without this JAX would grab a shared GPU and
# OOM, and GPU float32 accumulation would lift the parity noise floor.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "10")

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pt2eqx import compare_arrays, set_eqx_array  # noqa: E402


# ── upstream loading (importlib + sys.modules shims) ────────────────────────


def _pkg_stub(name: str, path: Path) -> types.ModuleType:
    """Namespace-package stand-in with a real ``__path__`` for relative imports."""
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    return mod


def _import_upstream(pdearena_root: Path):
    """Load ``pdearena.modules.conditioned.twod_unet.Unet`` with shims.

    Returns the ``Unet`` class.  Heavy pdearena/diffusers modules are
    replaced by inert stubs; only the light torch-only siblings the
    denoiser imports are actually loaded (from the pinned checkout).
    """
    root = pdearena_root / "pdearena"
    if not (root / "modules" / "conditioned" / "twod_unet.py").exists():
        raise FileNotFoundError(
            f"pdearena twod_unet.py not found under {pdearena_root}"
        )

    # package stubs with real __path__ so relative imports resolve
    for name, path in (
        ("pdearena", root),
        ("pdearena.modules", root / "modules"),
        ("pdearena.modules.conditioned", root / "modules" / "conditioned"),
    ):
        sys.modules.setdefault(name, _pkg_stub(name, path))

    # heavy modules the denoiser never touches -> inert stubs
    for heavy in (
        "pdearena.utils",
        "pdearena.data",
        "pdearena.ema",
        "pdearena.rollout",
        "pdearena.modules.loss",
        "pytorch_lightning",
        "diffusers",
    ):
        sys.modules.setdefault(heavy, types.ModuleType(heavy))

    # light torch-only siblings are imported on demand by twod_unet.py
    spec = importlib.util.spec_from_file_location(
        "pdearena.modules.conditioned.twod_unet",
        root / "modules" / "conditioned" / "twod_unet.py",
    )
    assert spec and spec.loader, "cannot build spec for upstream twod_unet"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.Unet


# ── weight transfer ─────────────────────────────────────────────────────────


def _eqx_path(name: str):
    """Map a torch ``state_dict`` key to a foundax attribute/index path.

    The eqx module mirrors the upstream module/attribute names
    (``res.conv1``, ``middle.res1``, ...), except the time embeddings
    (torch ``time_embed.0/2`` -> ``time_embed.linear1/linear2``) and the
    dead ``AttentionBlock.norm`` parameters that the upstream forward
    never uses (skipped).
    """
    if name in ("time_embed.0.weight", "time_embed.0.bias"):
        return [("time_embed", None), ("linear1", None), (name.rsplit(".", 1)[1], None)]
    if name in ("time_embed.2.weight", "time_embed.2.bias"):
        return [("time_embed", None), ("linear2", None), (name.rsplit(".", 1)[1], None)]
    if name in ("pde_emb.0.weight", "pde_emb.0.bias"):
        return [("pde_embed", None), ("linear1", None), (name.rsplit(".", 1)[1], None)]
    if name in ("pde_emb.2.weight", "pde_emb.2.bias"):
        return [("pde_embed", None), ("linear2", None), (name.rsplit(".", 1)[1], None)]
    parts = name.split(".")
    if "attn" in parts and "norm" in parts:
        return None  # dead GroupNorm inside AttentionBlock (never used upstream)
    path = []
    i = 0
    while i < len(parts):
        p = parts[i]
        if p.isdigit():
            # previous element was the container attr; attach the index to it
            assert path, f"unexpected numeric segment in {name!r}"
            attr, _ = path[-1]
            path[-1] = (attr, int(p))
        else:
            path.append((p, None))
        i += 1
    return path


def _transfer_weights(eqx_model, pt_model):
    """Copy every trainable tensor of the upstream model into the foundax model."""
    for name, tensor in pt_model.state_dict().items():
        path = _eqx_path(name)
        if path is None:
            continue
        value = tensor.detach().cpu().numpy()
        if name.endswith("weight") and tensor.ndim == 4:
            # regular torch Conv2d (out, in, kH, kW) -> foundax (kH, kW, in, out)
            value = value.transpose(2, 3, 1, 0)
            # torch ConvTranspose2d (in, out, kH, kW) -> foundax (kH, kW, in, out)
            # (only the Upsample blocks have transposed convs)
            if name.startswith("up.") and ".conv.weight" in name:
                value = tensor.detach().cpu().numpy().transpose(2, 3, 0, 1)
        eqx_model = set_eqx_array(eqx_model, path, value)
    return eqx_model


def _rezero_seeded(pt_model, seed: int):
    """Replace the upstream zero-module'd tensors with seeded random values.

    The upstream zero-initialises every residual block's ``conv2`` and the
    final ``conv`` (``zero_module``); re-seed exactly those so the parity
    exercises the full graph (documented in the module docstring).
    """
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in pt_model.named_parameters():
            if name.endswith(
                (".res.conv2.weight", ".res.conv2.bias", "final.weight", "final.bias")
            ):
                p.normal_(0.0, 0.02, generator=gen)


# ── comparison drivers ──────────────────────────────────────────────────────


def _build_pair(
    pdearena_root: Path,
    seed: int,
    *,
    hidden: int,
    ch_mults,
    n_blocks: int,
    H: int,
    W: int,
):
    import torch

    from foundax.architectures.pderefiner import pderefiner2d

    UpstreamUnet = _import_upstream(pdearena_root)

    torch.manual_seed(seed)
    pt = UpstreamUnet(
        n_input_scalar_components=1,
        n_input_vector_components=0,
        n_output_scalar_components=1,
        n_output_vector_components=0,
        time_history=2,
        time_future=1,
        hidden_channels=hidden,
        activation="gelu",
        norm=True,
        ch_mults=ch_mults,
        is_attn=(False,) * len(ch_mults),
        mid_attn=True,
        n_blocks=n_blocks,
        param_conditioning="scalar",
        use_scale_shift_norm=False,
        use1x1=True,
    ).eval()
    _rezero_seeded(pt, seed + 1000)

    eqx = pderefiner2d(
        n_input_scalar_components=1,
        n_input_vector_components=0,
        n_output_scalar_components=1,
        n_output_vector_components=0,
        time_history=2,
        time_future=1,
        hidden_channels=hidden,
        activation="gelu",
        norm=True,
        ch_mults=ch_mults,
        is_attn=(False,) * len(ch_mults),
        mid_attn=True,
        n_blocks=n_blocks,
        param_conditioning="scalar",
        use_scale_shift_norm=False,
        use1x1=True,
        key=jax.random.PRNGKey(seed),
    )
    eqx = eqx_denoiser_set(eqx, _transfer_weights(eqx.denoiser, pt))
    return pt, eqx


def eqx_denoiser_set(wrapper, new_denoiser):
    """Return a copy of the PDERefiner wrapper with its denoiser replaced."""
    import equinox as eqx

    return eqx.tree_at(lambda m: m.denoiser, wrapper, new_denoiser)


def compare_denoise_step(
    pdearena_root: Path,
    seed: int,
    *,
    hidden: int,
    ch_mults,
    n_blocks: int,
    H: int,
    W: int,
    t: int,
) -> bool:
    """Single denoising step with identical (time, noise, input) -- the gate."""
    import torch

    pt, eqx = _build_pair(
        pdearena_root,
        seed,
        hidden=hidden,
        ch_mults=ch_mults,
        n_blocks=n_blocks,
        H=H,
        W=W,
    )

    x_t = torch.randn(1, 2, 1, H, W)  # (B, T_in=2, C=1, H, W) history + noised step
    time_t = torch.full((1,), t * eqx.time_multiplier)
    z_t = torch.tensor([0.001])
    with torch.no_grad():
        pt_out = pt(x_t, time=time_t, z=z_t)[0].numpy()  # (T_out, C_out, H, W)

    x_j = x_t[0].numpy().transpose(0, 2, 3, 1)  # (T_in, H, W, C)
    eqx_out = np.asarray(
        eqx.denoise(x_j, t * eqx.time_multiplier, z=0.001)
    )  # (T_out, H, W, C)
    tag = f"PDERefiner denoise h{hidden} {H}x{W} t={t}"
    return compare_arrays(
        tag, pt_out.transpose(0, 2, 3, 1), eqx_out, atol=2e-4, rtol=0.0
    )


def _np_ddpm_step(model_output, t, sample, alphas_cumprod, variance_noise):
    """diffusers 0.17.1 ``DDPMScheduler.step`` (v_prediction, clip_sample=False)."""
    prev_t = t - 1
    alpha_prod_t = alphas_cumprod[t]
    alpha_prod_t_prev = alphas_cumprod[prev_t] if prev_t >= 0 else 1.0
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
        current_beta_t = 1.0 - alpha_prod_t / alpha_prod_t_prev
        variance = (1.0 - alpha_prod_t_prev) / (1.0 - alpha_prod_t) * current_beta_t
        variance = np.clip(variance, 1e-20, None)
        pred_prev_sample = pred_prev_sample + variance**0.5 * variance_noise
    return pred_prev_sample


def compare_rollout(
    pdearena_root: Path,
    seed: int,
    *,
    hidden: int,
    ch_mults,
    n_blocks: int,
    H: int,
    W: int,
) -> bool:
    """Full multi-step refinement rollout, fixed seed + transferred noise."""
    import torch

    from foundax.architectures.pderefiner import ddpm_step

    pt, eqx = _build_pair(
        pdearena_root,
        seed,
        hidden=hidden,
        ch_mults=ch_mults,
        n_blocks=n_blocks,
        H=H,
        W=W,
    )
    acp = np.asarray(eqx.alphas_cumprod)

    rng = np.random.default_rng(seed + 7)
    x_t = torch.tensor(
        rng.standard_normal((1, 1, 1, H, W)).astype(np.float32)
    )  # history (T_h=1)
    y_noised_t = torch.tensor(
        rng.standard_normal((1, 1, 1, H, W)).astype(np.float32)
    )  # initial noise
    x_j = x_t[0].numpy().transpose(0, 2, 3, 1)
    y_j = y_noised_t[0].numpy().transpose(0, 2, 3, 1)
    z = 0.001
    mult = eqx.time_multiplier

    for t in eqx.timesteps:
        # torch side
        x_in_t = torch.cat([x_t, y_noised_t], dim=1)
        time_t = torch.full((1,), t * mult)
        with torch.no_grad():
            pred_t = pt(x_in_t, time=time_t, z=torch.tensor([z]))[
                0
            ].numpy()  # (1,1,H,W)
        vn_t = rng.standard_normal((1, 1, H, W)).astype(np.float32) if t > 0 else None
        y_noised_t = torch.tensor(
            _np_ddpm_step(pred_t, t, y_noised_t.numpy(), acp, vn_t)
        )
        # foundax side, same noise
        x_in_j = np.concatenate([x_j, y_j], axis=0)
        pred_j = np.asarray(eqx.denoise(x_in_j, t * mult, z))  # (1,H,W,1)
        vn_j = vn_t[0].transpose(1, 2, 0) if vn_t is not None else None
        y_j = np.asarray(ddpm_step(pred_j, t, y_j, eqx.alphas_cumprod, vn_j))

    tag = f"PDERefiner rollout h{hidden} {H}x{W}"
    return compare_arrays(
        tag, y_noised_t[0].numpy().transpose(0, 2, 3, 1), y_j, atol=2e-4, rtol=0.0
    )


def run_structural_check(seed: int) -> int:
    from foundax.architectures.pderefiner import pderefiner2d

    print("[PDERefiner] Structural check (JAX only)")
    m = pderefiner2d(
        hidden_channels=8, ch_mults=(1, 2), n_blocks=1, key=jax.random.PRNGKey(seed)
    )
    x = jax.random.normal(jax.random.PRNGKey(seed + 1), (2, 8, 8, 1))
    y = m.denoise(x, time=2 * m.time_multiplier, z=0.001)
    print(f"  output shape: {y.shape}, finite: {bool(jnp.all(jnp.isfinite(y)))}")
    return 0 if bool(jnp.all(jnp.isfinite(y))) else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--pderefiner-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "og_repos" / "pdearena",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    oracle_present = (
        find_spec("torch") is not None
        and (
            args.pderefiner_root
            / "pdearena"
            / "modules"
            / "conditioned"
            / "twod_unet.py"
        ).exists()
    )
    if not oracle_present:
        print("torch or upstream missing — JAX-only structural check.")
        return run_structural_check(args.seed)

    print("=" * 70)
    print(
        "PDE-Refiner: pdearena conditioned 2-D U-Net denoiser vs foundax Equinox port"
    )
    print(f"  reference: {args.pderefiner_root}")
    print(f"  seed:      {args.seed}")
    print("=" * 70)

    ok = [
        compare_denoise_step(
            args.pderefiner_root,
            args.seed,
            hidden=16,
            ch_mults=(1, 2, 2),
            n_blocks=2,
            H=16,
            W=16,
            t=2,
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 1,
            hidden=32,
            ch_mults=(1, 2, 2, 4),
            n_blocks=2,
            H=16,
            W=16,
            t=0,
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 2,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            H=8,
            W=8,
            t=3,
        ),
        compare_rollout(
            args.pderefiner_root,
            args.seed + 3,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            H=8,
            W=8,
        ),
    ]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

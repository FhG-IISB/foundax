#!/usr/bin/env python3
"""
PDE-Refiner: Microsoft pdearena reference vs foundax Equinox port.

Parity target: the **conditioned U-Net denoiser** of PDE-Refiner (Lippe et
al., NeurIPS 2023, arXiv:2308.05732) -- the learned part of
``pdearena.models.pderefiner.PDERefiner``.  Upstream: Microsoft ``pdearena``
pinned at commit ``78a8b03`` (MIT, local numerical oracle only, never
vendored or redistributed).  PDERefiner instantiates its denoiser from the
conditioned registry (``COND_MODEL_REGISTRY``) and calls it
``model(x_in, time=k*time_multiplier, z=cond)``.

* **2-D (oracle):** ``pdearena.modules.conditioned.twod_unet.Unet`` with
  ``norm=True, mid_attn=True, use1x1=True`` and
  ``param_conditioning="scalar"`` (the task-pinned "matching
  pdearena.modules.twod_unet.Unet (norm=True, mid_attn=True, use1x1)"
  specification, in the conditioned module that the paper actually uses).
* **1-D (oracle):** ``pdearena.modules.conditioned.oned_unet.Unet``, the
  ``_mode='1D'`` path of PDERefiner, with the paper's
  Kuramoto-Sivashinsky 1-D benchmark configuration: the registry entry
  ``Unetmod-1d-64`` (``hidden_channels=64, norm=True``, no mid-attention,
  no 1x1) plus the ``kuramotosivashinsky1d.yaml`` settings
  ``param_conditioning="scalar_2"`` and circular convolution padding
  (``padding_mode="circular"`` -- PDERefiner applies it by re-binding
  ``nn.Conv1d``; this script does the same around the upstream
  construction).
* **3-D (experimental -- no upstream oracle; naive-reference parity):**
  pdearena has no conditioned 3-D U-Net (its ``threed.py`` is a
  Maxwell-ResNet, a different architecture).  The 3-D variant
  ``pderefiner3d``/``CondUnet3D`` is verified here only against an
  **independently written naive PyTorch reference** -- the 2-D upstream
  code generalized to 3-D axes (conv/transpose/groupnorm/attention) --
  and must be treated as **experimental** wherever it appears.

The upstream modules are loaded with ``importlib`` + ``sys.modules``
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
import functools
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

try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ── upstream loading (importlib + sys.modules shims) ────────────────────────


def _pkg_stub(name: str, path: Path) -> types.ModuleType:
    """Namespace-package stand-in with a real ``__path__`` for relative imports."""
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    return mod


def _import_upstream(pdearena_root: Path, module: str = "twod_unet"):
    """Load ``pdearena.modules.conditioned.<module>.Unet`` with shims.

    ``module`` is ``"twod_unet"`` or ``"oned_unet"``.  Returns the ``Unet``
    class.  Heavy pdearena/diffusers modules are replaced by inert stubs;
    only the light torch-only siblings the denoiser imports are actually
    loaded (from the pinned checkout).
    """
    root = pdearena_root / "pdearena"
    fname = f"{module}.py"
    if not (root / "modules" / "conditioned" / fname).exists():
        raise FileNotFoundError(f"pdearena {fname} not found under {pdearena_root}")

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

    # light torch-only siblings are imported on demand by the unet module
    spec = importlib.util.spec_from_file_location(
        f"pdearena.modules.conditioned.{module}",
        root / "modules" / "conditioned" / fname,
    )
    assert spec and spec.loader, f"cannot build spec for upstream {module}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.Unet


# ── weight transfer ─────────────────────────────────────────────────────────


def _eqx_path(name: str):
    """Map a torch ``state_dict`` key to a foundax attribute/index path.

    The eqx module mirrors the upstream module/attribute names
    (``res.conv1``, ``middle.res1``, ...), except the time/PDE embeddings
    (torch ``time_embed.0/2`` -> ``time_embed.linear1/linear2``;
    ``pde_emb`` -> the foundax ``pde_embed`` tuple of ``_TimeEmbed``) and
    the dead ``AttentionBlock.norm`` parameters that the upstream forward
    never uses (skipped).
    """
    parts = name.split(".")
    if parts[0] == "time_embed":
        # upstream: plain Sequential -> time_embed.0/2.<w|b>
        linear = "linear1" if parts[1] == "0" else "linear2"
        return [("time_embed", None), (linear, None), (parts[2], None)]
    if parts[0] == "pde_emb":
        # twod_unet: pde_emb.<j>.<w|b> (plain Sequential)         -> pde_embed[0]
        # oned_unet: pde_emb.<i>.<j>.<w|b> (ModuleList, per param) -> pde_embed[i]
        if len(parts) == 3:
            pde_idx, j, end = 0, int(parts[1]), parts[2]
        elif len(parts) == 4:
            pde_idx, j, end = int(parts[1]), int(parts[2]), parts[3]
        else:
            raise AssertionError(f"unexpected pde_emb key {name!r}")
        linear = {"0": "linear1", "2": "linear2"}.get(str(j))
        if linear is None:
            raise AssertionError(f"unexpected pde_emb key {name!r}")
        return [("pde_embed", pde_idx), (linear, None), (end, None)]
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


def _transfer_weights(eqx_model, pt_model, ndim: int = 2):
    """Copy every trainable tensor of the upstream model into the foundax model."""
    for name, tensor in pt_model.state_dict().items():
        path = _eqx_path(name)
        if path is None:
            continue
        value = tensor.detach().cpu().numpy()
        if name.endswith("weight") and tensor.ndim == ndim + 2:
            # nd-D regular conv: torch (out, in, k...) -> foundax (k..., in, out)
            # nd-D transposed conv (only the Upsample blocks have them):
            #   torch (in, out, k...) -> foundax (k..., in, out)
            if name.startswith("up.") and ".conv.weight" in name:
                value = value.transpose(*range(2, ndim + 2), 0, 1)
            else:
                value = value.transpose(*range(2, ndim + 2), 1, 0)
        eqx_model = set_eqx_array(eqx_model, path, value)
    return eqx_model


def _rezero_seeded(pt_model, seed: int):
    """Replace the upstream zero-module'd tensors with seeded random values.

    The upstream zero-initialises every residual block's ``conv2`` and the
    final ``conv`` (``zero_module``); re-seed exactly those so the parity
    exercises the full graph (documented in the module docstring).
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in pt_model.named_parameters():
            if name.endswith(
                (".res.conv2.weight", ".res.conv2.bias", "final.weight", "final.bias")
            ):
                p.normal_(0.0, 0.02, generator=gen)


# ── independent naive 3-D reference (experimental, no upstream oracle) ─────
# Written from the 2-D upstream pdearena code generalized to 3-D axes
# (conv/transpose/groupnorm/attention) -- NOT derived from the foundax port.
# Only defined when torch is importable so the script still runs the
# JAX-only structural check in envs without torch.

if _HAS_TORCH:

    def _fourier_embedding(timesteps, dim: int, max_period: float = 10000.0):
        """Sinusoidal embedding, cos-first (upstream ``condition_utils.fourier_embedding``)."""
        half = dim // 2
        freqs = torch.exp(
            -torch.tensor(max_period, dtype=torch.float32).log()
            * torch.arange(0, half, dtype=torch.float32)
            / half
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def _zero_module(module):
        """Zero out the parameters of a module and return it (upstream helper)."""
        for p in module.parameters():
            p.detach().zero_()
        return module

    def _conv3d_layer(c_in, c_out, kernel_size, stride=1, padding=-1):
        if padding < 0:
            padding = (
                kernel_size // 2
                if isinstance(kernel_size, int)
                else kernel_size[0] // 2
            )
        return torch.nn.Conv3d(
            c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding
        )

    class _NaiveResBlock3D(torch.nn.Module):
        """3-D residual block (2-D upstream ``ResidualBlock`` generalized)."""

        def __init__(
            self,
            in_channels,
            out_channels,
            cond_channels,
            activation="gelu",
            norm=False,
            n_groups=1,
        ):
            super().__init__()
            if activation != "gelu":
                raise NotImplementedError(f"activation {activation!r} not implemented")
            self.activation = torch.nn.GELU()
            self.conv1 = _conv3d_layer(in_channels, out_channels, 3)
            self.conv2 = _zero_module(_conv3d_layer(out_channels, out_channels, 3))
            if in_channels != out_channels:
                self.shortcut = _conv3d_layer(in_channels, out_channels, 1)
            else:
                self.shortcut = torch.nn.Identity()
            self.norm1 = (
                torch.nn.GroupNorm(n_groups, in_channels)
                if norm
                else torch.nn.Identity()
            )
            self.norm2 = (
                torch.nn.GroupNorm(n_groups, out_channels)
                if norm
                else torch.nn.Identity()
            )
            self.cond_emb = torch.nn.Linear(cond_channels, out_channels)

        def forward(self, x, emb):
            h = self.conv1(self.activation(self.norm1(x)))
            emb_out = self.cond_emb(emb)
            while len(emb_out.shape) < len(h.shape):
                emb_out = emb_out[..., None]
            h = h + emb_out
            h = self.conv2(self.activation(self.norm2(h)))
            return h + self.shortcut(x)

    class _NaiveAttn3D(torch.nn.Module):
        """3-D self-attention over all grid points (2-D upstream ``AttentionBlock`` generalized)."""

        def __init__(self, n_channels, n_heads=1, d_k=None, n_groups=1):
            super().__init__()
            if d_k is None:
                d_k = n_channels
            self.norm = torch.nn.GroupNorm(n_groups, n_channels)  # dead (never applied)
            self.projection = torch.nn.Linear(n_channels, n_heads * d_k * 3)
            self.output = torch.nn.Linear(n_heads * d_k, n_channels)
            self.scale = d_k**-0.5
            self.n_heads = n_heads
            self.d_k = d_k

        def forward(self, x):
            B, C = x.shape[0], x.shape[1]
            tok = x.view(B, C, -1).permute(0, 2, 1)  # (B, D*H*W, C)
            qkv = self.projection(tok).view(B, -1, self.n_heads, 3 * self.d_k)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            attn = torch.einsum("bihd,bjhd->bijh", q, k) * self.scale
            attn = attn.softmax(dim=1)
            res = torch.einsum("bijh,bjhd->bihd", attn, v)
            res = res.view(B, -1, self.n_heads * self.d_k)
            res = self.output(res)
            res = res + tok
            return res.permute(0, 2, 1).view(*x.shape)

    class _NaiveDownBlock3D(torch.nn.Module):
        def __init__(
            self,
            in_channels,
            out_channels,
            cond_channels,
            has_attn=False,
            norm=False,
            activation="gelu",
        ):
            super().__init__()
            self.res = _NaiveResBlock3D(
                in_channels,
                out_channels,
                cond_channels,
                activation=activation,
                norm=norm,
            )
            self.attn = _NaiveAttn3D(out_channels) if has_attn else torch.nn.Identity()

        def forward(self, x, emb):
            x = self.res(x, emb)
            x = self.attn(x)
            return x

    class _NaiveUpBlock3D(torch.nn.Module):
        def __init__(
            self,
            in_channels,
            out_channels,
            cond_channels,
            has_attn=False,
            norm=False,
            activation="gelu",
        ):
            super().__init__()
            self.res = _NaiveResBlock3D(
                in_channels + out_channels,
                out_channels,
                cond_channels,
                activation=activation,
                norm=norm,
            )
            self.attn = _NaiveAttn3D(out_channels) if has_attn else torch.nn.Identity()

        def forward(self, x, emb):
            x = self.res(x, emb)
            x = self.attn(x)
            return x

    class _NaiveMiddleBlock3D(torch.nn.Module):
        def __init__(
            self,
            n_channels,
            cond_channels,
            has_attn=False,
            norm=False,
            activation="gelu",
        ):
            super().__init__()
            self.res1 = _NaiveResBlock3D(
                n_channels, n_channels, cond_channels, activation=activation, norm=norm
            )
            self.attn = _NaiveAttn3D(n_channels) if has_attn else torch.nn.Identity()
            self.res2 = _NaiveResBlock3D(
                n_channels, n_channels, cond_channels, activation=activation, norm=norm
            )

        def forward(self, x, emb):
            x = self.res1(x, emb)
            x = self.attn(x)
            x = self.res2(x, emb)
            return x

    class _NaiveDownsample3D(torch.nn.Module):
        def __init__(self, n_channels):
            super().__init__()
            self.conv = _conv3d_layer(n_channels, n_channels, 3, stride=2, padding=1)

        def forward(self, x):
            return self.conv(x)

    class _NaiveUpsample3D(torch.nn.Module):
        def __init__(self, n_channels):
            super().__init__()
            self.conv = torch.nn.ConvTranspose3d(
                n_channels, n_channels, (4, 4, 4), (2, 2, 2), (1, 1, 1)
            )

        def forward(self, x):
            return self.conv(x)

    class _NaiveCondUnet3D(torch.nn.Module):
        """Independent naive 3-D conditioned U-Net (2-D upstream ``twod_unet.Unet`` generalized).

        *(experimental -- no upstream oracle; naive-reference parity)*  Only
        ``param_conditioning="scalar"`` is supported.
        """

        def __init__(
            self,
            n_input_scalar_components,
            n_input_vector_components,
            n_output_scalar_components,
            n_output_vector_components,
            time_history,
            time_future,
            hidden_channels,
            activation="gelu",
            norm=False,
            ch_mults=(1, 2, 2, 4),
            is_attn=(False, False, False, False),
            mid_attn=False,
            n_blocks=2,
            param_conditioning=None,
            use_scale_shift_norm=False,
            use1x1=False,
            n_dims=3,
        ):
            super().__init__()
            if activation != "gelu":
                raise NotImplementedError(f"activation {activation!r} not implemented")
            if use_scale_shift_norm:
                raise NotImplementedError(
                    "use_scale_shift_norm not supported in naive reference"
                )
            if param_conditioning is not None and param_conditioning != "scalar":
                raise NotImplementedError(
                    f"naive reference supports only 'scalar' conditioning, got {param_conditioning!r}"
                )
            self.n_input_scalar_components = n_input_scalar_components
            self.n_input_vector_components = n_input_vector_components
            self.n_output_scalar_components = n_output_scalar_components
            self.n_output_vector_components = n_output_vector_components
            self.hidden_channels = hidden_channels
            n_resolutions = len(ch_mults)
            insize = time_history * (
                n_input_scalar_components + n_input_vector_components * 2
            )
            n_channels = hidden_channels
            time_embed_dim = hidden_channels * 4
            self.activation = torch.nn.GELU()
            self.time_embed = torch.nn.Sequential(
                torch.nn.Linear(hidden_channels, time_embed_dim),
                self.activation,
                torch.nn.Linear(time_embed_dim, time_embed_dim),
            )
            if param_conditioning is not None:
                self.pde_emb = torch.nn.Sequential(
                    torch.nn.Linear(hidden_channels, time_embed_dim),
                    self.activation,
                    torch.nn.Linear(time_embed_dim, time_embed_dim),
                )
            self.image_proj = _conv3d_layer(insize, n_channels, 1 if use1x1 else 3)

            down = []
            out_channels = in_channels = n_channels
            for i in range(n_resolutions):
                out_channels = in_channels * ch_mults[i]
                for _ in range(n_blocks):
                    down.append(
                        _NaiveDownBlock3D(
                            in_channels,
                            out_channels,
                            time_embed_dim,
                            has_attn=is_attn[i],
                            norm=norm,
                            activation=activation,
                        )
                    )
                    in_channels = out_channels
                if i < n_resolutions - 1:
                    down.append(_NaiveDownsample3D(in_channels))
            self.down = torch.nn.ModuleList(down)

            self.middle = _NaiveMiddleBlock3D(
                out_channels,
                time_embed_dim,
                has_attn=mid_attn,
                norm=norm,
                activation=activation,
            )

            up = []
            in_channels = out_channels
            for i in reversed(range(n_resolutions)):
                out_channels = in_channels
                for _ in range(n_blocks):
                    up.append(
                        _NaiveUpBlock3D(
                            in_channels,
                            out_channels,
                            time_embed_dim,
                            has_attn=is_attn[i],
                            norm=norm,
                            activation=activation,
                        )
                    )
                out_channels = in_channels // ch_mults[i]
                up.append(
                    _NaiveUpBlock3D(
                        in_channels,
                        out_channels,
                        time_embed_dim,
                        has_attn=is_attn[i],
                        norm=norm,
                        activation=activation,
                    )
                )
                in_channels = out_channels
                if i > 0:
                    up.append(_NaiveUpsample3D(in_channels))
            self.up = torch.nn.ModuleList(up)

            self.norm = (
                torch.nn.GroupNorm(8, n_channels) if norm else torch.nn.Identity()
            )
            out_channels = time_future * (
                n_output_scalar_components + n_output_vector_components * 2
            )
            self.final = _zero_module(
                _conv3d_layer(in_channels, out_channels, 1 if use1x1 else 3)
            )

        def forward(self, x, time=None, z=None):
            orig_shape = x.shape
            x = x.reshape(x.size(0), -1, *x.shape[3:])  # collapse (T, C)
            emb = 0
            if time is not None:
                emb = emb + self.time_embed(
                    _fourier_embedding(time, self.hidden_channels)
                )
            if z is not None:
                if z.ndim == 1:
                    z = z[:, None]
                emb = emb + self.pde_emb(
                    _fourier_embedding(z[..., 0], self.hidden_channels)
                )
            x = self.image_proj(x)
            h = [x]
            for m in self.down:
                if isinstance(m, _NaiveDownsample3D):
                    x = m(x)
                else:
                    x = m(x, emb)
                h.append(x)
            x = self.middle(x, emb)
            for m in self.up:
                if isinstance(m, _NaiveUpsample3D):
                    x = m(x)
                else:
                    s = h.pop()
                    x = torch.cat((x, s), dim=1)
                    x = m(x, emb)
            x = self.final(self.activation(self.norm(x)))
            return x.reshape(
                orig_shape[0],
                -1,
                (self.n_output_scalar_components + self.n_output_vector_components * 2),
                *orig_shape[3:],
            )


# ── comparison drivers ──────────────────────────────────────────────────────


def eqx_denoiser_set(wrapper, new_denoiser):
    """Return a copy of the PDERefiner wrapper with its denoiser replaced."""
    import equinox as eqx

    return eqx.tree_at(lambda m: m.denoiser, wrapper, new_denoiser)


def _build_pair_2d(pdearena_root, seed, *, hidden, ch_mults, n_blocks, H, W):
    from foundax.architectures.pderefiner import pderefiner2d

    UpstreamUnet = _import_upstream(pdearena_root, "twod_unet")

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
    eqx = eqx_denoiser_set(eqx, _transfer_weights(eqx.denoiser, pt, ndim=2))
    return pt, eqx


def _build_pair_1d(
    pdearena_root,
    seed,
    *,
    hidden,
    ch_mults,
    n_blocks,
    L,
    param_conditioning="scalar_2",
    mid_attn=False,
    use1x1=False,
):
    from foundax.architectures.pderefiner import pderefiner1d

    UpstreamUnet = _import_upstream(pdearena_root, "oned_unet")

    # Mirror pdearena.models.pderefiner.PDERefiner._mode='1D': the KS-1D
    # benchmark yaml sets padding_mode="circular" by re-binding nn.Conv1d
    # before constructing the model.  Restore afterwards.
    plain_conv1d = torch.nn.Conv1d
    torch.nn.Conv1d = functools.partial(torch.nn.Conv1d, padding_mode="circular")
    try:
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
            mid_attn=mid_attn,
            n_blocks=n_blocks,
            param_conditioning=param_conditioning,
            use_scale_shift_norm=False,
            use1x1=use1x1,
            n_dims=1,
        ).eval()
    finally:
        torch.nn.Conv1d = plain_conv1d
    _rezero_seeded(pt, seed + 1000)

    eqx = pderefiner1d(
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
        mid_attn=mid_attn,
        n_blocks=n_blocks,
        param_conditioning=param_conditioning,
        use_scale_shift_norm=False,
        use1x1=use1x1,
        padding_mode="circular",
        key=jax.random.PRNGKey(seed),
    )
    eqx = eqx_denoiser_set(eqx, _transfer_weights(eqx.denoiser, pt, ndim=1))
    return pt, eqx


def _build_pair_3d(seed, *, hidden, ch_mults, n_blocks, D, H, W):
    """3-D pair from the naive reference (experimental -- no upstream oracle)."""
    from foundax.architectures.pderefiner import pderefiner3d

    torch.manual_seed(seed)
    pt = _NaiveCondUnet3D(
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

    eqx = pderefiner3d(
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
    eqx = eqx_denoiser_set(eqx, _transfer_weights(eqx.denoiser, pt, ndim=3))
    return pt, eqx


def _build_pair(
    pdearena_root,
    seed,
    *,
    hidden,
    ch_mults,
    n_blocks,
    dims,
    ndim,
    param_conditioning,
    mid_attn=False,
):
    """Dispatch to the 1-D/2-D/3-D pair builders."""
    if ndim == 1:
        return _build_pair_1d(
            pdearena_root,
            seed,
            hidden=hidden,
            ch_mults=ch_mults,
            n_blocks=n_blocks,
            L=dims[0],
            param_conditioning=param_conditioning,
            mid_attn=mid_attn,
        )
    if ndim == 2:
        return _build_pair_2d(
            pdearena_root,
            seed,
            hidden=hidden,
            ch_mults=ch_mults,
            n_blocks=n_blocks,
            H=dims[0],
            W=dims[1],
        )
    if ndim == 3:
        return _build_pair_3d(
            seed,
            hidden=hidden,
            ch_mults=ch_mults,
            n_blocks=n_blocks,
            D=dims[0],
            H=dims[1],
            W=dims[2],
        )
    raise ValueError(f"ndim {ndim} not supported")


def compare_denoise_step(
    pdearena_root,
    seed,
    *,
    hidden,
    ch_mults,
    n_blocks,
    dims,
    t,
    ndim=2,
    param_conditioning="scalar",
    mid_attn=False,
) -> bool:
    """Single denoising step with identical (time, noise, input) -- the gate."""
    pt, eqx = _build_pair(
        pdearena_root,
        seed,
        hidden=hidden,
        ch_mults=ch_mults,
        n_blocks=n_blocks,
        dims=dims,
        ndim=ndim,
        param_conditioning=param_conditioning,
        mid_attn=mid_attn,
    )
    th = eqx.denoiser.time_history
    perm = (0, *range(2, ndim + 2), 1)  # (T, C, *spatial) -> (T, *spatial, C)

    multi = param_conditioning == "scalar_2"
    zv = [0.001, 0.002] if multi else 0.001
    zt = torch.tensor([zv])  # (B=1, n_params): [[a, b]] for scalar_2, [a] for scalar
    x_t = torch.randn(1, th, 1, *dims)  # (B, T_in, C=1, *spatial) history + noised step
    time_t = torch.full((1,), t * eqx.time_multiplier)
    with torch.no_grad():
        pt_out = pt(x_t, time=time_t, z=zt)[0].numpy()  # (T_out, C_out, *spatial)

    x_j = x_t[0].numpy().transpose(*perm)  # (T_in, *spatial, C)
    z_j = jnp.asarray(zv)
    eqx_out = np.asarray(eqx.denoise(x_j, t * eqx.time_multiplier, z=z_j))

    tag = f"PDERefiner denoise h{hidden} {'x'.join(map(str, dims))} t={t}"
    if ndim == 3:
        tag += " (naive, experimental)"
    return compare_arrays(tag, pt_out.transpose(*perm), eqx_out, atol=2e-4, rtol=0.0)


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
    pdearena_root,
    seed,
    *,
    hidden,
    ch_mults,
    n_blocks,
    dims,
    ndim=2,
    param_conditioning="scalar",
) -> bool:
    """Full multi-step refinement rollout, fixed seed + transferred noise."""
    from foundax.architectures.pderefiner import ddpm_step

    pt, eqx = _build_pair(
        pdearena_root,
        seed,
        hidden=hidden,
        ch_mults=ch_mults,
        n_blocks=n_blocks,
        dims=dims,
        ndim=ndim,
        param_conditioning=param_conditioning,
    )
    acp = np.asarray(eqx.alphas_cumprod.value)
    th = eqx.denoiser.time_history
    tf = eqx.denoiser.time_future
    perm = (0, *range(2, ndim + 2), 1)

    multi = param_conditioning == "scalar_2"
    zv = [0.001, 0.002] if multi else 0.001
    zt = torch.tensor([zv])  # (B=1, n_params): [[a, b]] for scalar_2, [a] for scalar
    z_j = jnp.asarray(zv)

    rng = np.random.default_rng(seed + 7)
    x_t = torch.tensor(
        rng.standard_normal((1, th - tf, 1, *dims)).astype(np.float32)
    )  # history
    y_noised_t = torch.tensor(
        rng.standard_normal((1, tf, 1, *dims)).astype(np.float32)
    )  # initial noise
    x_j = x_t[0].numpy().transpose(*perm)
    y_j = y_noised_t[0].numpy().transpose(*perm)
    mult = eqx.time_multiplier

    for t in eqx.timesteps:
        # torch side
        x_in_t = torch.cat([x_t, y_noised_t], dim=1)
        time_t = torch.full((1,), t * mult)
        with torch.no_grad():
            pred_t = pt(x_in_t, time=time_t, z=zt)[0].numpy()  # (1, tf, C, *spatial)
        vn_t = (
            rng.standard_normal((1, tf, 1, *dims)).astype(np.float32) if t > 0 else None
        )
        y_noised_t = torch.tensor(
            _np_ddpm_step(pred_t, t, y_noised_t.numpy(), acp, vn_t)
        )
        # foundax side, same noise
        x_in_j = np.concatenate([x_j, y_j], axis=0)
        pred_j = np.asarray(eqx.denoise(x_in_j, t * mult, z_j))  # (tf, *spatial, C)
        vn_j = vn_t[0].transpose(*perm) if vn_t is not None else None
        y_j = np.asarray(ddpm_step(pred_j, t, y_j, eqx.alphas_cumprod.value, vn_j))

    tag = f"PDERefiner rollout h{hidden} {'x'.join(map(str, dims))}"
    if ndim == 3:
        tag += " (naive, experimental)"
    return compare_arrays(
        tag, y_noised_t[0].numpy().transpose(*perm), y_j, atol=2e-4, rtol=0.0
    )


def run_structural_check(seed: int) -> int:
    from foundax.architectures.pderefiner import (
        pderefiner1d,
        pderefiner2d,
        pderefiner3d,
    )

    print("[PDERefiner] Structural check (JAX only)")
    ok = True

    m2 = pderefiner2d(
        hidden_channels=8, ch_mults=(1, 2), n_blocks=1, key=jax.random.PRNGKey(seed)
    )
    x2 = jax.random.normal(jax.random.PRNGKey(seed + 1), (2, 8, 8, 1))
    y2 = m2.denoise(x2, time=2 * m2.time_multiplier, z=0.001)
    ok &= y2.shape == (1, 8, 8, 1) and bool(jnp.all(jnp.isfinite(y2)))
    print(f"  2-D: out {tuple(y2.shape)}, finite: {bool(jnp.all(jnp.isfinite(y2)))}")

    m1 = pderefiner1d(
        hidden_channels=8, ch_mults=(1, 2), n_blocks=1, key=jax.random.PRNGKey(seed + 2)
    )
    x1 = jax.random.normal(jax.random.PRNGKey(seed + 3), (2, 16, 1))
    y1 = m1.denoise(x1, time=2 * m1.time_multiplier, z=jnp.asarray([0.001, 0.002]))
    ok &= y1.shape == (1, 16, 1) and bool(jnp.all(jnp.isfinite(y1)))
    print(f"  1-D: out {tuple(y1.shape)}, finite: {bool(jnp.all(jnp.isfinite(y1)))}")

    m3 = pderefiner3d(
        hidden_channels=8, ch_mults=(1, 2), n_blocks=1, key=jax.random.PRNGKey(seed + 4)
    )
    x3 = jax.random.normal(jax.random.PRNGKey(seed + 5), (2, 4, 4, 4, 1))
    y3 = m3.denoise(x3, time=2 * m3.time_multiplier, z=0.001)
    ok &= y3.shape == (1, 4, 4, 4, 1) and bool(jnp.all(jnp.isfinite(y3)))
    print(f"  3-D: out {tuple(y3.shape)}, finite: {bool(jnp.all(jnp.isfinite(y3)))}")

    return 0 if ok else 1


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
    print("PDE-Refiner: pdearena conditioned U-Net denoiser vs foundax Equinox port")
    print(f"  reference: {args.pderefiner_root}")
    print(f"  seed:      {args.seed}")
    print("=" * 70)

    ok = [
        # 2-D oracle parity (T15 regression guard)
        compare_denoise_step(
            args.pderefiner_root,
            args.seed,
            hidden=16,
            ch_mults=(1, 2, 2),
            n_blocks=2,
            dims=(16, 16),
            t=2,
            ndim=2,
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 1,
            hidden=32,
            ch_mults=(1, 2, 2, 4),
            n_blocks=2,
            dims=(16, 16),
            t=0,
            ndim=2,
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 2,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(8, 8),
            t=3,
            ndim=2,
        ),
        compare_rollout(
            args.pderefiner_root,
            args.seed + 3,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(8, 8),
            ndim=2,
        ),
        # 1-D oracle parity (pdearena oned_unet, KS-1D config)
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 10,
            hidden=64,
            ch_mults=(1, 2, 2, 4),
            n_blocks=2,
            dims=(128,),
            t=2,
            ndim=1,
            param_conditioning="scalar_2",
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 11,
            hidden=64,
            ch_mults=(1, 2, 2, 4),
            n_blocks=2,
            dims=(64,),
            t=0,
            ndim=1,
            param_conditioning="scalar_2",
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 12,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(64,),
            t=3,
            ndim=1,
            param_conditioning="scalar",
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 14,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(64,),
            t=1,
            ndim=1,
            param_conditioning="scalar",
            mid_attn=True,
        ),
        compare_rollout(
            args.pderefiner_root,
            args.seed + 13,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(64,),
            ndim=1,
            param_conditioning="scalar_2",
        ),
        # 3-D experimental -- naive-reference parity (no upstream oracle)
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 20,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(8, 8, 8),
            t=2,
            ndim=3,
        ),
        compare_denoise_step(
            args.pderefiner_root,
            args.seed + 21,
            hidden=16,
            ch_mults=(1, 2, 2),
            n_blocks=1,
            dims=(8, 8, 8),
            t=0,
            ndim=3,
        ),
        compare_rollout(
            args.pderefiner_root,
            args.seed + 22,
            hidden=8,
            ch_mults=(1, 2),
            n_blocks=1,
            dims=(8, 8, 8),
            ndim=3,
        ),
    ]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

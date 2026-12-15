# Architectures

Every model foundax ships, grouped into three tables: core architectures, KAN variants, and foundation-model wrappers. Constructors are all in `foundax/__init__.py`; usage examples live in the per-family pages linked below.

## 1. Core architectures

Direct Equinox implementations in `foundax/architectures/`, exposed via `foundax.nn`.

| Constructor(s) | Family | Reference | Notes |
|---|---|---|---|
| `fx.linear`, `fx.mlp` | Linear / MLP | — | Pointwise heads, simple regression, small shared subnetworks |
| `fx.fno1d`, `fx.fno2d`, `fx.fno3d` | Fourier Neural Operator | Li et al. 2020 — [arXiv:2010.08895](https://arxiv.org/abs/2010.08895) | Spectral mixing on structured grids |
| `fx.unet1d`, `fx.unet2d`, `fx.unet3d` | U-Net | Ronneberger et al. 2015 — [arXiv:1505.04597](https://arxiv.org/abs/1505.04597) | Encoder-decoder with skip connections |
| `fx.transformer` | Generic transformer | Vaswani et al. 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762); JAX port from [voyager-jhk/JaxTransformer](https://github.com/voyager-jhk/JaxTransformer) | Sequence-to-sequence baseline |
| `fx.deeponet` | Deep Operator Network | Lu et al. 2019 — [arXiv:1910.03193](https://arxiv.org/abs/1910.03193) | Branch / trunk factorisation; configurable sub-networks |
| `fx.cno2d` | Continuous Neural Operator | Raonić et al. 2023 — [arXiv:2302.01178](https://arxiv.org/abs/2302.01178); code from [bogdanraonic3/AI_Science_Engineering](https://github.com/bogdanraonic3/AI_Science_Engineering) | Hierarchical convolutional operator on 2D fields |
| `fx.mgno1d`, `fx.mgno2d` | Multigrid Neural Operator | He et al. 2023 — [arXiv:2310.19809](https://arxiv.org/abs/2310.19809) | Restriction / prolongation inspired by multigrid solvers |
| `fx.geofno` | Geo-FNO | Li et al. 2022 — [arXiv:2207.05209](https://arxiv.org/abs/2207.05209); code from [neuraloperator/Geo-FNO](https://github.com/neuraloperator/Geo-FNO) | Learned deformation of a 2-D point cloud onto a latent uniform grid; non-uniform Fourier transform in and out, FFT Fourier layers on the grid |
| `fx.geofno_nodal` | Node-basis geometry-aware FNO | [PKU-CMEGroup/NeuralOperator](https://github.com/PKU-CMEGroup/NeuralOperator) | Fourier bases evaluated directly at the mesh nodes with integration weights; no latent grid (formerly `fx.geofno`) |
| `fx.pcno` | Point-Cloud Neural Operator | [PKU-CMEGroup/NeuralOperator](https://github.com/PKU-CMEGroup/NeuralOperator) | Operator learning on point clouds |
| `fx.pit` | Position-induced Transformer | Chen & Wu 2024 — [arXiv:2405.09285](https://arxiv.org/abs/2405.09285) | Coordinate-aware attention with distance-based weights |
| `fx.pointnet` | PointNet | Qi et al. 2017 — [arXiv:1612.00593](https://arxiv.org/abs/1612.00593) | Unordered point-set encoder–decoder |
| `fx.gnot`, `fx.cgptno`, `fx.moegptno` | GNOT family | Hao et al., ICML 2023 — [arXiv:2302.14376](https://arxiv.org/abs/2302.14376) | Transformer-style operator learning on irregular domains, with optional mixture-of-experts routing |
| `fx.dit2d`, `fx.dit3d` | Diffusion Transformer (DiT) | Peebles & Xie 2022 — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) | Patch + sinusoidal positional embedding; flow-matching backbone |
| `fx.ffno2d`, `fx.ffno3d` | Factorized FNO | Tran et al. 2023 — [arXiv:2111.13802](https://arxiv.org/abs/2111.13802) | `d` independent 1-D spectral convs; reduces O(m^d·C²) to O(d·m·C²) |
| `fx.wno1d`, `fx.wno2d`, `fx.wno3d` | Wavelet Neural Operator | Tripura & Chakraborty 2022 — [arXiv:2205.02191](https://arxiv.org/abs/2205.02191) | Multi-scale DWT decomposition with Daubechies-8 wavelets |
| `fx.transolver`, `fx.transolver2d`, `fx.transolver3d` | Transolver (Physics-Attention) | Wu et al., ICML 2024 — [arXiv:2402.02366](https://arxiv.org/abs/2402.02366); code from [thuml/Transolver](https://github.com/thuml/Transolver) | Slice-based linear attention over learnable physical groups; unstructured + structured 2D/3D variants |
| `fx.sfno2d` | Spherical Fourier Neural Operator | Bonev et al., ICML 2023 — [arXiv:2306.03838](https://arxiv.org/abs/2306.03838); reference code [NVIDIA/torch-harmonics](https://github.com/NVIDIA/torch-harmonics) | FFT replaced by a real-valued spherical harmonic transform (pure-JAX, no exotic deps); Gauss–Legendre or equiangular grid |
| `fx.gaot`, `fx.gaot.S/M/L`, `fx.gaot_S/M/L` | GAOT | Gao et al., NeurIPS 2025 — [arXiv:2505.18781](https://arxiv.org/abs/2505.18781); code from [camlab-ethz/GAOT](https://github.com/camlab-ethz/GAOT) (**no upstream license**) | MAGNO encoder → UViT transformer → MAGNO decoder; geometry-aware operator learning on arbitrary meshes with CSR neighbor graphs |
| `fx.uno`, `fx.uno1d`, `fx.uno2d`, `fx.uno3d` | U-NO (U-shaped Neural Operator) | Rahman et al., TMLR 2023 — [arXiv:2204.11127](https://arxiv.org/abs/2204.11127); parity oracle [neuraloperator/neuraloperator](https://github.com/neuraloperator/neuraloperator) | U-shaped encoder–decoder over the FNO spectral stack with horizontal skips and spectral/bicubic/linear resampling |
| `fx.lno1d`, `fx.lno2d`, `fx.lno3d` | LNO (Laplace Neural Operator) | Cao, Goswami & Karniadakis 2024 — [arXiv:2303.10528](https://arxiv.org/abs/2303.10528); parity oracle [qianyingcao/Laplace-Neural-Operator](https://github.com/qianyingcao/Laplace-Neural-Operator) | Laplace transform along the time axis with trainable poles/residues; 1-D ODE, 2-D beam and 3-D shallow-water variants |
| `fx.afno1d`, `fx.afno2d`, `fx.afno3d` | AFNO (Adaptive Fourier Neural Operator) | Guibas et al., NeurIPS 2021 — [arXiv:2111.13587](https://arxiv.org/abs/2111.13587); parity oracle [NVlabs/AFNO-transformer](https://github.com/NVlabs/AFNO-transformer) (**CC BY-NC-SA 4.0**, local oracle only) | Fourier token mixing with block-diagonal channel mixing and softshrink sparsity. `afno3d` is **experimental** (no upstream oracle; naive-reference parity) |
| `fx.pderefiner1d`, `fx.pderefiner2d`, `fx.pderefiner3d` | PDE-Refiner | Lippe et al., NeurIPS 2023 — [arXiv:2308.05732](https://arxiv.org/abs/2308.05732); parity oracle [microsoft/pdearena](https://github.com/microsoft/pdearena) | Conditioned U-Net denoiser + deterministic DDPM refinement loop. `pderefiner3d` is **experimental** (no upstream oracle; naive-reference parity) |

See [Core Models](core-models.md) for detailed usage notes per family.

---

## 2. Kolmogorov–Arnold Networks

All 17 variants share the same constructor surface (`in_features`, `output_dim`, `hidden_dims`, `num_layers`, `key=...`) plus basis-specific hyperparameters.

| Factory | Basis | Key hyperparameters | Reference |
|---|---|---|---|
| `fx.kan` | B-spline + SiLU residual | `grid_size`, `spline_order` | Liu et al. 2024 — [arXiv:2404.19756](https://arxiv.org/abs/2404.19756) |
| `fx.kan.efficient` | B-spline (memory-optimised) | `grid_size`, `spline_order` | Blealtan 2024 — [github.com/Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan) |
| `fx.kan.fast` | Gaussian RBF | `grid_size`, `grid_range` | Li 2024 — [arXiv:2405.06721](https://arxiv.org/abs/2405.06721) |
| `fx.kan.fourier` | sin/cos series | `num_frequencies` | GistNoesis 2024 — [github.com/GistNoesis/FourierKAN](https://github.com/GistNoesis/FourierKAN) |
| `fx.kan.chebyshev` | Chebyshev T_n | `degree` | SS 2024 — [arXiv:2405.07200](https://arxiv.org/abs/2405.07200) |
| `fx.kan.jacobi` | Jacobi P_n^(α,β) | `degree`, `alpha`, `beta` | Aghaei 2024 (*fKAN*) — [arXiv:2406.07456](https://arxiv.org/abs/2406.07456) |
| `fx.kan.legendre` | Legendre P_n | `degree` | Seydi 2024 — [arXiv:2406.02583](https://arxiv.org/abs/2406.02583) |
| `fx.kan.wavelet` | Mexican hat / Morlet / Shannon / DoG | `num_scales`, `wavelet_type` | Bozorgasl & Chen 2024 (*Wav-KAN*) — [arXiv:2405.12832](https://arxiv.org/abs/2405.12832) |
| `fx.kan.taylor` | Truncated power series | `degree` | Muyuzhierchengse 2024 — [github.com/Muyuzhierchengse/TaylorKAN](https://github.com/Muyuzhierchengse/TaylorKAN) |
| `fx.kan.hermite` | Hermite He_n | `degree` | Seydi 2024 — [arXiv:2406.02583](https://arxiv.org/abs/2406.02583) |
| `fx.kan.laguerre` | Laguerre L_n | `degree` | Seydi 2024 — [arXiv:2406.02583](https://arxiv.org/abs/2406.02583) |
| `fx.kan.bernstein` | Bernstein polynomials | `degree` | Seydi 2024 — [arXiv:2406.02583](https://arxiv.org/abs/2406.02583) |
| `fx.kan.relu` | (ReLU·ReLU)^order on a grid | `grid_size`, `order` | Qiu et al. 2024 — [arXiv:2406.02075](https://arxiv.org/abs/2406.02075) |
| `fx.kan.rational` | Padé-style rational Chebyshev | `degree` | Aghaei 2024 (*rKAN*) — [arXiv:2406.14495](https://arxiv.org/abs/2406.14495) |
| `fx.kan.sinc` | sinc basis on a grid | `grid_size`, `grid_range` | Yu et al. 2024 (*SincKAN*) — [arXiv:2410.04096](https://arxiv.org/abs/2410.04096) |
| `fx.kan.gram` | Orthonormal Legendre (Gram limit) | `degree` | Seydi 2024 — [arXiv:2406.02583](https://arxiv.org/abs/2406.02583) |
| `fx.kan.bsrbf` | B-spline + RBF concatenation | `grid_size`, `rbf_grid_size` | Ta 2024 (*BSRBF-KAN*) — [arXiv:2406.11173](https://arxiv.org/abs/2406.11173) |

### Structural blocks

| Factory | Description | Reference |
|---|---|---|
| `fx.kan.conv1d`, `fx.kan.conv2d`, `fx.kan.conv3d` | KAN convolution (any basis) | Bodner et al. 2024 — [arXiv:2406.13155](https://arxiv.org/abs/2406.13155) |
| `fx.kan.spectral_block1d/2d/3d` | FNO spectral block + KAN channel mixer | FNO: Li et al. 2020 — [arXiv:2010.08895](https://arxiv.org/abs/2010.08895); KAN: Liu et al. 2024 — [arXiv:2404.19756](https://arxiv.org/abs/2404.19756) |
| `fx.kan.res_block` | Residual KAN block | ResNet pattern: He et al. 2015 — [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) |
| `fx.kan.attention_block` | Pre-norm transformer block with KAN feed-forward | Yang & Wang 2024 (*KAT*) — [arXiv:2409.10594](https://arxiv.org/abs/2409.10594); attention: Vaswani et al. 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |

See the dedicated [KAN page](kan.md) for basis details, choice guidance, and runnable pipe examples.

---

## 3. Foundation-model wrappers

Each namespace wraps a vendored JAX implementation in `repos/jax_*`. Pretrained weights are downloaded separately, mostly from Hugging Face.

| Namespace | Variants | Backbone | Reference | Weights license |
|---|---|---|---|---|
| `fx.poseidon` | `T`, `B`, `L` | ScOT (Swin-style hierarchical operator transformer) | Herde et al. 2024 — [arXiv:2405.19101](https://arxiv.org/abs/2405.19101) | CC-BY-NC-4.0 |
| `fx.morph` | `Ti`, `S`, `M`, `L` | ViT3D regression | Rautela et al. 2025 — [arXiv:2509.21670](https://arxiv.org/abs/2509.21670) | MIT |
| `fx.mpp` | `Ti`, `S`, `B`, `L` | AViT (axial vision transformer) | McCabe et al., NeurIPS 2024 — [openreview/DKSI3bULiZ](https://openreview.net/forum?id=DKSI3bULiZ) | MIT |
| `fx.walrus` | `base` | Isotropic encoder–processor–decoder (1.29B params) | McCabe et al. 2025 — [arXiv:2511.15684](https://arxiv.org/abs/2511.15684) | MIT |
| `fx.bcat` | `base` | Block-causal transformer (patched spatio-temporal) | Liu et al. 2025 — [arXiv:2501.18972](https://arxiv.org/abs/2501.18972) | MIT |
| `fx.pdeformer2` | `small`, `base`, `fast` | Graphormer encoder + INR decoder with hypernetwork | Ye et al. 2025 — [arXiv:2507.15409](https://arxiv.org/abs/2507.15409) | Apache-2.0 |
| `fx.dpot` | `Ti`, `S`, `M`, `L`, `H` | DPOTNet (AFNO / Fourier-style mixing) | Hao et al., ICML 2024 — [arXiv:2403.03542](https://arxiv.org/abs/2403.03542) | Apache-2.0 |
| `fx.prose` | `fd_1to1`, `fd_2to1`, `ode_2to1`, `pde_2to1` | Transformer sequence-to-sequence (FD / ODE / PDE tasks) | Liu et al. 2023 — [arXiv:2309.16816](https://arxiv.org/abs/2309.16816); follow-up Sun et al. 2024 — [arXiv:2404.12355](https://arxiv.org/abs/2404.12355) | MIT |
| `fx.timesfm` | `small` | Decoder-only transformer for time-series forecasting (200M, Flax NNX wrap of `google-research/timesfm`; pure-JAX `__call__`, JIT + fine-tuning — see below) | Das et al. 2024 — [arXiv:2310.10688](https://arxiv.org/abs/2310.10688) | Apache-2.0 |

> Weights keep their upstream licenses — see [THIRD_PARTY_LICENSES](https://github.com/FhG-IISB/foundax/blob/main/THIRD_PARTY_LICENSES); Poseidon weights are non-commercial.

### TimesFM — wrap rather than port

`fx.timesfm` is the first foundation-model entry exposed by *wrapping* upstream code rather than re-porting it: TimesFM 2.5 is a Flax NNX model maintained by Google, and we expose it through a thin `eqx.Module` shell that splits the upstream NNX module via `nnx.split` into a static `GraphDef` and a JAX-array `State` pytree. The wrap pattern is appropriate here because the model is mainly used for inference + fine-tuning of the full surface (rather than architecture surgery), and re-porting 200M NNX params with no functional gain would be high-effort to maintain in lockstep with Google's releases.

Capabilities (verified by `scripts/compare_timesfm.py`):

- **Forward parity vs upstream `forecast()`** — float32 noise (~8e-7 max abs diff on a 3-series, horizon-64 test).
- **JIT** — `eqx.filter_jit(model)` works (also ~6e-7 vs eager); the inner `model.decode` is already `@nnx.jit`'d upstream.
- **Fine-tuning** — `eqx.filter_grad` finds the full ~231M-param `state` tree (NNX packs into 25 leaves via internal `nnx.vmap` over the layer stack); standard `optax.adamw` + `eqx.apply_updates` step strictly decreases an MSE loss on a synthetic forecasting task.
- **Channel-last, unbatched API** — `(context, 1) → (horizon, 1)` for single series; `(B, context, 1) → (B, horizon, 1)` for batched.

For `.eqx` checkpoint serialisation, use [jNO](https://github.com/FhG-IISB/jNO) — `jno.nn.wrap(fx.timesfm.small(horizon=24)).initialize('./timesfm.eqx')` handles the save/load + optimizer state.

Limitations:

- `jax.vmap` over the wrapper is **not** supported — the upstream `decode()` uses `nnx.scan` internally for the per-layer carry, which trips JAX's trace-context check when an outer `vmap` is active. Use the explicit `(B, context, 1)` batched form instead — JIT specialises per batch shape and is equally efficient.
- TimesFM 2.5 is strictly univariate; the channel axis is always size 1.
- Each distinct `horizon` triggers a separate JIT trace; build one model per horizon you need.
- Pretrained-only — there is no “fresh init from scratch” path through this wrapper. For from-scratch training you would interact with the upstream NNX module directly.

See [Foundation Models](equinox-architectures.md) for per-namespace usage.

For the pipe API (`fx.block`, `|`, `fx.dot`, `fx.add`, `fx.cat`) and time-conditioning primitives, see [Getting Started](getting-started.md).

---

## 4. Parity verification against PyTorch upstreams

For every wired-up architecture we run a numerical-parity test that **instantiates the actual upstream PyTorch class, copies its weights tensor-by-tensor into the foundax Equinox port, runs both forwards on the same input, and compares element-wise**. Numbers below are generated by `scripts/parity_table.py` (which calls every compare script and parses its output), and confirmed to match end-to-end via `pixi run verify 'models=[...]'`.

| Architecture | Test | Input → Output | Max abs diff | Rel L2 | PyTorch reference |
|---|---|---|---|---|---|
| Transolver | Transolver Irregular | (64, 2) coords + (64, 1) func → (64, 1) | 3.081e-06 | 3.547e-05 | [thuml/Transolver](https://github.com/thuml/Transolver) |
|  | Transolver Structured2D | (16, 16, 2) coords + (16, 16, 1) func → (256, 1)¹ | 7.786e-07 | 3.627e-06 |  |
| SFNO | SHT forward | (32, 64) lat-lon → (8, 8) | 3.778e-08 | 1.573e-07 | [NVIDIA/torch-harmonics](https://github.com/NVIDIA/torch-harmonics) |
|  | SHT inverse | (8, 8) spectral → (32, 64) | 1.192e-07 | 1.069e-07 |  |
|  | SphericalConv2d | (32, 64, 2) → (32, 64, 3) | 3.912e-08 | 1.973e-07 |  |
|  | SFNO2d full | (16, 32, 3) → (16, 32, 2) | 4.782e-05 | 4.181e-05 |  |
| FFNO | FactorizedSpectralConv2d | (16, 16, 8) → (16, 16, 8) | 2.384e-07 | 1.144e-07 | [alasdairtran/fourierflow](https://github.com/alasdairtran/fourierflow) |
|  | FactorizedSpectralConv3d | (8, 10, 12, 6) → (8, 10, 12, 6) | 5.364e-07 | 1.340e-07 |  |
| FNO | SpectralConv1d | (32, 4) → (32, 6) | 2.384e-07 | 1.925e-07 | [neuraloperator/neuraloperator](https://github.com/neuraloperator/neuraloperator) |
|  | SpectralConv2d | (16, 20, 3) → (16, 20, 5) | 3.129e-07 | 2.058e-07 |  |
|  | SpectralConv3d | (12, 14, 16, 3) → (12, 14, 16, 4) | 3.576e-07 | 2.340e-07 |  |
| WNO² | WNO1d structural | (32, 2) → (32, 2) | — | — | [TapasTripura/WNO](https://github.com/TapasTripura/WNO) (structural only) |
|  | WNO2d structural | (32, 32, 2) → (32, 32, 2) | — | — |  |
| DiT | DiTBlock (upstream conv.) | (16, 32) tokens + (32,) cond → (16, 32) | 2.980e-07 | 5.244e-08 | [facebookresearch/DiT](https://github.com/facebookresearch/DiT) |
| GNOT | LinearAttention | (1, 12, 32) → (1, 12, 32) | 5.960e-08 | 1.054e-07 | [HaoZhongkai/GNOT](https://github.com/HaoZhongkai/GNOT) |
|  | LinearCrossAttention | (1, 10, 32) query + 2×(1, 16, 32) branches → (1, 10, 32) | 1.192e-07 | 1.009e-07 |  |
|  | CrossAttentionBlock | (1, 10, 32) query + 2×(1, 16, 32) branches → (1, 10, 32) | 1.724e-04 | 5.044e-05 |  |
| GAOT | (a) linear / no attn / no geoembed | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 7.451e-07 | 1.233e-06 | [camlab-ethz/GAOT](https://github.com/camlab-ethz/GAOT) |
|  | (b) linear / cosine attn / no geoembed | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 7.451e-07 | 1.236e-06 |  |
|  | (c1) linear / dot_product attn / no geoembed | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 1.013e-06 | 1.547e-06 |  |
|  | (c2) linear / cosine attn / geoembed=statistical | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 1.878e-06 | 5.371e-06 |  |
|  | (c) linear / dot_product attn / geoembed=statistical | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 8.941e-07 | 1.092e-06 |  |
|  | (d) linear / cosine attn / geoembed=pointnet/mean | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 2.198e-07 | 2.352e-06 |  |
|  | (e) linear / cosine attn / geoembed=statistical / 5 layers | (40, 2) phys / 8×8 latent / 20 query (vmap B=3) → (3, 20, 1) | 4.917e-07 | 1.846e-06 |  |
| UNO | UNO1d | (24, 2) → (24, 1) | 4.284e-08 | 7.804e-07 | [neuraloperator/neuraloperator](https://github.com/neuraloperator/neuraloperator) |
|  | UNO2d | (16, 16, 2) → (16, 16, 1) | 1.490e-07 | 3.162e-07 |  |
|  | UNO3d | (12, 12, 12, 2) → (12, 12, 12, 1) | 5.960e-08 | 2.619e-06 |  |
| LNO | LNO3d | (8, 8, 8, 1) → (8, 8, 8, 1) | 6.184e-06 | 2.137e-05 | [qianyingcao/Laplace-Neural-Operator](https://github.com/qianyingcao/Laplace-Neural-Operator) |
|  | LNO3d | (8, 8, 8, 1) → (10, 6, 8, 1) | 4.500e-06 | 3.389e-06 |  |
|  | LNO1d[1D_Duffing_c0,sin] | (64, 1) → (64, 1) | 2.861e-06 | 3.206e-06 |  |
|  | LNO1d[1D_Pendulum_c0,grid,sin] | (64, 1) + grid → (64, 1) | 1.013e-06 | 7.330e-07 |  |
|  | LNO1d[1D_Lorenz_rho5,grid,tanh] | (64, 1) + grid → (64, 1) | 2.384e-07 | 3.432e-07 |  |
|  | LNO1d[1D_Duffing_c05,sin] | (48, 1) → (48, 1) | 9.179e-06 | 6.699e-06 |  |
|  | LNO2d[2D_Beam] | (16, 16, 1) → (16, 16, 1) | 1.365e-05 | 2.720e-05 |  |
|  | LNO2d[2D_Beam] | (16, 16, 1) → (12, 10, 1) | 3.515e-05 | 3.634e-05 |  |
| AFNO | AFNO2D 16x16 C32 blocks4 thr0.01 | (16, 16, 32) → (16, 16, 32) | 1.192e-07 | 5.451e-09 | [NVlabs/AFNO-transformer](https://github.com/NVlabs/AFNO-transformer) |
|  | AFNO2D 16x16 C32 blocks4 thr0.0 | (16, 16, 32) → (16, 16, 32) | 2.384e-07 | 9.530e-09 |  |
|  | AFNO2D 15x17 C16 blocks4 thr0.01 | (15, 17, 16) → (15, 17, 16) | 1.192e-07 | 9.480e-09 |  |
|  | AFNO2D 32x24 C64 blocks8 thr0.01 | (32, 24, 64) → (32, 24, 64) | 2.384e-07 | 9.347e-09 |  |
|  | AFNO2D 8x8 C16 blocks2 thr0.01 | (8, 8, 16) → (8, 8, 16) | 1.192e-07 | 9.001e-09 |  |
|  | AFNO1D N32 C32 blocks4 thr0.01 act=relu | (32, 32) → (32, 32) | 1.192e-07 | 8.938e-09 |  |
|  | AFNO1D N32 C32 blocks4 thr0.0 act=gelu | (32, 32) → (32, 32) | 1.192e-07 | 9.466e-09 |  |
|  | AFNO1D N16 C16 blocks2 thr0.01 act=relu | (16, 16) → (16, 16) | 1.192e-07 | 9.940e-09 |  |
|  | AFNO1D N48 C64 blocks8 thr0.01 act=relu | (48, 64) → (48, 64) | 1.192e-07 | 9.983e-09 |  |
|  | AFNO1D N31 C32 blocks4 thr0.0 act=gelu | (31, 32) → (31, 32) | 1.192e-07 | 1.169e-08 |  |
|  | AFNO3D 8x8x8 C32 blocks4 thr0.01 act=relu (naive, experimental) | (8, 8, 8, 32) → (8, 8, 8, 32) | 2.384e-07 | 9.364e-09 |  |
|  | AFNO3D 8x8x8 C32 blocks4 thr0.0 act=gelu (naive, experimental) | (8, 8, 8, 32) → (8, 8, 8, 32) | 2.384e-07 | 1.086e-08 |  |
|  | AFNO3D 6x7x9 C16 blocks4 thr0.01 act=relu (naive, experimental) | (6, 7, 9, 16) → (6, 7, 9, 16) | 1.192e-07 | 8.346e-09 |  |
|  | AFNO3D 12x10x8 C64 blocks8 thr0.0 act=gelu (naive, experimental) | (12, 10, 8, 64) → (12, 10, 8, 64) | 2.384e-07 | 1.222e-08 |  |
|  | AFNO2D self-consistency (vs jax_dpot) | (16, 16, 32) → (16, 16, 32) | 0.000e+00 | 0.000e+00 |  |
| PDE-Refiner | PDERefiner denoise h16 16x16 t=2 | (2, 16, 16, 1) + t, z → (1, 16, 16, 1) | 5.960e-08 | 3.947e-07 | [microsoft/pdearena](https://github.com/microsoft/pdearena) |
|  | PDERefiner denoise h32 16x16 t=0 | (2, 16, 16, 1) + t, z → (1, 16, 16, 1) | 1.341e-07 | 3.638e-07 |  |
|  | PDERefiner denoise h8 8x8 t=3 | (2, 8, 8, 1) + t, z → (1, 8, 8, 1) | 7.264e-08 | 6.352e-07 |  |
|  | PDERefiner rollout h8 8x8 | (1, 8, 8, 1) history + noise (3 steps) → (1, 8, 8, 1) | 5.215e-08 | 1.636e-07 |  |
|  | PDERefiner denoise h64 128 t=2 | (2, 128, 1) + t, z (scalar_2) → (1, 128, 1) | 2.384e-07 | 6.464e-07 |  |
|  | PDERefiner denoise h64 64 t=0 | (2, 64, 1) + t, z (scalar_2) → (1, 64, 1) | 1.788e-07 | 3.795e-07 |  |
|  | PDERefiner denoise h8 64 t=3 | (2, 64, 1) + t, z → (1, 64, 1) | 4.470e-08 | 2.181e-07 |  |
|  | PDERefiner denoise h8 64 t=1 | (2, 64, 1) + t, z (mid_attn) → (1, 64, 1) | 5.215e-08 | 3.134e-07 |  |
|  | PDERefiner rollout h8 64 | (1, 64, 1) history + noise (3 steps) → (1, 64, 1) | 4.470e-08 | 1.556e-07 |  |
|  | PDERefiner denoise h8 8x8x8 t=2 (naive, experimental) | (2, 8, 8, 8, 1) + t, z → (1, 8, 8, 8, 1) | 1.416e-07 | 6.695e-07 |  |
|  | PDERefiner denoise h16 8x8x8 t=0 (naive, experimental) | (2, 8, 8, 8, 1) + t, z → (1, 8, 8, 8, 1) | 1.490e-07 | 4.795e-07 |  |
|  | PDERefiner rollout h8 8x8x8 (naive, experimental) | (1, 8, 8, 8, 1) history + noise (3 steps) → (1, 8, 8, 8, 1) | 1.118e-07 | 2.088e-07 |  |

¹ foundax's structured-2D input is `(16, 16, …)` channel-last; the parity output shape is flattened to `(256, 1)` only to match upstream's `(B, N, C)` layout for the diff. The foundax model returns `(16, 16, 1)` natively.

² WNO is a structural-only check rather than a numerical parity test because upstream uses Daubechies-6 with symmetric extension via `pytorch_wavelets`, while foundax uses Daubechies-8 with zero-boundary in pure JAX. No shared input + shared weights configuration produces matching output.

**Notes on what's compared.**
- *Transolver*: full upstream `Model` class, both Irregular and Structured 2D variants. The most complete comparison in the table.
- *SFNO*: upstream `RealSHT` / `InverseRealSHT` primitives are real; the wrapping SFNO recipe is built in PT to match foundax's own (no canonical SFNO class exists upstream).
- *FFNO*: upstream `SpectralConv2d` / 3D primitives directly. The full upstream `FNOFactorized2DBlock` has per-block FeedForward MLPs not present in our cleaner wrapper.
- *FNO*: upstream `SpectralConv` (legacy module) with `factorization=None`, `fft_norm='ortho'`, `bias=False` to match foundax conventions.
- *DiT*: upstream `DiTBlock` against an Equinox port that mirrors upstream's design choices (SiLU + GELU-tanh + no-affine LN). foundax's user-facing `dit2d` uses different conventions by design (no class labels, exact GELU, no `learn_sigma`, no SiLU before the adaLN projections, adaLN-Zero on the gates only).
- *GNOT*: upstream `LinearAttention`, `LinearCrossAttention`, and `CrossAttentionBlock` primitives. The full `CGPTNO.forward` needs `dgl` for graph batching, which the parity test bypasses via sys.modules stub.
- *GAOT*: the full upstream `GAOT` model class end-to-end (MAGNO encoder → UViT → MAGNO decoder), across 7 attention/geoembed/depth configurations. This is one of the most complete comparisons in the table. The upstream repo carries no code license; no pretrained weights have been released.
- *UNO*: the full upstream `neuralop.models.uno.UNO` end-to-end in all three dimensions (1-D linear, 2-D bicubic, and 3-D spectral resample paths all exercised). The oracle repo (`neuraloperator` @ a6648ee) is cloned locally under `og_repos/` (MIT, local-only numerical oracle, never vendored).
- *LNO*: upstream `3D_shallow/LNO.py` (variant 1) plus the 1-D ODE and 2-D beam example classes embedded in the upstream `main.py` files, in all three dimensions. The oracle repo (`Laplace-Neural-Operator` @ 78c64ef) is cloned locally under `og_repos/` (MIT, local-only numerical oracle, never vendored).
- *AFNO*: 1-D and 2-D upstream `AFNO` classes from the NVlabs repo (`AFNO-transformer` @ 941e924, **CC BY-NC-SA 4.0 — local oracle only, never redistributed**; see THIRD_PARTY_LICENSES), plus a bitwise self-consistency check against the in-house DPOT Equinox `AFNO2D`. The **3-D variant is experimental**: NVlabs ships no 3-D AFNO, so it is verified against an independently written naive PyTorch reference of the paper's equations (marked `(naive, experimental)` in the table — no upstream-parity claim).
- *PDE-Refiner*: upstream pdearena conditioned U-Net denoisers (`twod_unet` 2-D, `oned_unet` 1-D KS config) plus the deterministic multi-step refinement rollout with identical seed + transferred noise. The oracle repo (`pdearena` @ 78a8b03) is cloned locally under `og_repos/` (MIT, local-only numerical oracle, never vendored). The **3-D variant is experimental**: pdearena has no conditioned 3-D U-Net, so it is verified against an independently written naive PyTorch reference (marked `(naive, experimental)` in the table — no upstream-parity claim).

**Metric.** "Max abs diff" is element-wise `max(|pt − jax|)` on a forward pass with identical inputs and transferred weights. "Rel L2" is `‖pt − jax‖₂ / ‖pt‖₂` — the closest analog to a relative RMSE. All numerical values are at float32 noise floor.

**Reproduce.** Install dev deps (`pixi install -e dev`), then either:
- Generate the table from scratch: `pixi run --environment dev python scripts/parity_table.py`
- Run the orchestrated Hydra pipeline: `pixi run verify 'models=[transolver,sfno,ffno,fno,wno,dit,gnot,gaot,uno,lno,afno,pderefiner]'`
- Per-model: `pixi run verify-transolver`, `verify-sfno`, `verify-ffno`, `verify-fno`, `verify-wno`, `verify-dit`, `verify-gnot`, `verify-gaot`, `verify-uno`, `verify-lno`, `verify-afno`, `verify-pderefiner`

Compare-script source lives in `scripts/compare_<name>.py`; the shared PT→EQX weight-transfer helpers are in `scripts/_pt2eqx.py`.

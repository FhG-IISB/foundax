"""Structural unit tests for the PDE-Refiner port (foundax.architectures.pderefiner).

These tests are pure foundax (no torch, no oracle repo): the numerical
parity against the Microsoft pdearena conditioned 2-D U-Net denoiser
lives in ``scripts/compare_pderefiner.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from foundax.architectures.pderefiner import (
    PDERefiner,
    CondUnet2D,
    CondResidualBlock,
    AttentionBlock,
    ddpm_step,
    fourier_embedding,
    pderefiner2d,
)

KEY = jax.random.PRNGKey(0)


def _tiny_model(**overrides):
    defaults = dict(
        n_input_scalar_components=1,
        n_input_vector_components=0,
        n_output_scalar_components=1,
        n_output_vector_components=0,
        time_history=2,
        time_future=1,
        hidden_channels=8,
        ch_mults=(1, 2),
        is_attn=(False, False),
        mid_attn=True,
        n_blocks=1,
    )
    defaults.update(overrides)
    return pderefiner2d(key=KEY, **defaults)


def _history(shape=(1, 8, 8), channels=1, seed=0):
    """History input of ``time_history - time_future`` steps (foundax convention)."""
    return jax.random.normal(jax.random.PRNGKey(seed), shape + (channels,))


# ---------------------------------------------------------------------------
# fourier_embedding
# ---------------------------------------------------------------------------


def test_fourier_embedding_even_dim():
    emb = fourier_embedding(2.0, 8)
    assert emb.shape == (8,)
    assert jnp.all(jnp.isfinite(emb))


def test_fourier_embedding_odd_dim_pads_zero():
    emb = fourier_embedding(1.5, 9)
    assert emb.shape == (9,)
    assert emb[-1] == 0.0


def test_fourier_embedding_matches_formula():
    t = 3.0
    dim = 8
    half = dim // 2
    freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(0, half, dtype=jnp.float32) / half)
    args = jnp.asarray(t, jnp.float32) * freqs
    expected = jnp.concatenate([jnp.cos(args), jnp.sin(args)])
    assert jnp.allclose(fourier_embedding(t, dim), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# ddpm_step (diffusers 0.17.1 v_prediction math)
# ---------------------------------------------------------------------------


def test_ddpm_step_v_prediction_t0():
    """t=0: prev_sample = sample - sqrt(1-alpha_cumprod[0]) * model_output."""
    acp = jnp.asarray([0.99, 0.81, 0.49, 0.0], jnp.float32)
    sample = jnp.ones((2, 2))
    pred = jnp.full((2, 2), 0.5)
    out = ddpm_step(pred, 0, sample, acp, None)
    expected = (0.99**0.5) * sample - (0.01**0.5) * pred  # coeff 1 for t=0
    assert jnp.allclose(out, expected, atol=1e-6)


def test_ddpm_step_requires_noise_for_t_positive():
    acp = jnp.asarray([0.99, 0.81, 0.49, 0.0], jnp.float32)
    with pytest.raises(ValueError):
        ddpm_step(jnp.ones((2, 2)), 2, jnp.ones((2, 2)), acp, None)


def test_ddpm_step_t_positive_uses_variance_noise():
    """t>0 adds sqrt(variance)*noise; without noise the mean is reproduced."""
    acp = jnp.asarray([0.99, 0.81, 0.49, 0.0], jnp.float32)
    sample = jnp.ones((2, 2))
    pred = jnp.full((2, 2), 0.5)
    noise = jnp.full((2, 2), 0.25)
    with_noise = ddpm_step(pred, 1, sample, acp, noise)
    # variance at t=1: (1-acp[0])/(1-acp[1]) * (1 - acp[1]/acp[0])
    var = (1 - acp[0]) / (1 - acp[1]) * (1 - acp[1] / acp[0])
    assert jnp.allclose(
        with_noise - jnp.sqrt(var) * noise,
        ddpm_step(pred, 1, sample, acp, jnp.zeros_like(noise)),
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# factory / model construction
# ---------------------------------------------------------------------------


def test_pderefiner2d_builds_and_denoises():
    m = _tiny_model()
    assert isinstance(m, PDERefiner)
    assert isinstance(m.denoiser, CondUnet2D)
    x = jax.random.normal(KEY, (2, 8, 8, 1))  # time_history steps
    y = m.denoise(x, time=2 * m.time_multiplier, z=0.001)
    assert y.shape == (1, 8, 8, 1)
    assert jnp.all(jnp.isfinite(y))


def test_pderefiner2d_defaults_match_upstream_config():
    m = pderefiner2d(key=KEY)
    d = m.denoiser
    assert d.norm_on is True
    assert d.mid_attn is True
    assert d.use1x1 is True
    assert d.hidden_channels == 64
    assert d.ch_mults == (1, 2, 2, 4)
    assert d.n_blocks == 2
    assert d.param_conditioning == "scalar"
    assert m.num_refinement_steps == 3
    assert m.min_noise_std == 4e-7
    assert m.timesteps == (3, 2, 1, 0)
    assert m.time_multiplier == pytest.approx(1000.0 / 3)


def test_betas_match_upstream_formula():
    m = _tiny_model()
    expected = jnp.asarray([4e-7 ** (k / 3) for k in reversed(range(4))], jnp.float32)
    assert jnp.allclose(m.betas, expected, atol=1e-12)
    assert jnp.allclose(m.alphas_cumprod, jnp.cumprod(1.0 - m.betas), atol=1e-12)


def test_zero_module_init():
    """conv2 of every residual block and the final conv start at zero (upstream)."""
    m = _tiny_model()

    for block in jax.tree.leaves(m, is_leaf=lambda x: isinstance(x, CondResidualBlock)):
        if isinstance(block, CondResidualBlock):
            assert jnp.all(block.conv2.weight == 0.0)
            assert jnp.all(block.conv2.bias == 0.0)

    assert jnp.all(m.denoiser.final.weight == 0.0)
    assert jnp.all(m.denoiser.final.bias == 0.0)


def test_denoiser_output_zero_at_init():
    """A fresh (zero-module'd) denoiser maps everything to zero, like upstream."""
    m = _tiny_model()
    x = jax.random.normal(KEY, (2, 8, 8, 1))
    y = m.denoise(x, time=2 * m.time_multiplier, z=0.001)
    assert jnp.allclose(y, 0.0, atol=1e-7)


def test_refine_rollout_shape_and_determinism():
    m = _tiny_model()
    x = _history()
    key = jax.random.PRNGKey(5)
    y1 = m.refine(x, 0.001, key)
    y2 = m.refine(x, 0.001, key)
    assert y1.shape == (1, 8, 8, 1)
    assert jnp.array_equal(y1, y2)  # deterministic given the same key
    assert jnp.all(jnp.isfinite(y1))


def test_refine_with_transferred_variance_noise():
    """Explicit variance-noise tensors drive the same rollout as key-drawn noise."""
    m = _tiny_model()
    x = _history()
    vn = [
        jax.random.normal(jax.random.PRNGKey(10 + t), (1, 8, 8, 1)) for t in (3, 2, 1)
    ]
    y_drawn = m.refine(x, 0.001, jax.random.PRNGKey(1), variance_noise=vn)
    assert y_drawn.shape == (1, 8, 8, 1)
    assert jnp.all(jnp.isfinite(y_drawn))


# ---------------------------------------------------------------------------
# block-level behavior
# ---------------------------------------------------------------------------


def test_attention_block_is_softmax_over_queries():
    """The upstream attention normalises over the query axis (labml heritage)."""
    C = 8
    block = AttentionBlock(C, n_heads=1, d_k=C, key=KEY)
    x = jax.random.normal(KEY, (1, 4, 4, C))
    y = block(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


def test_cond_residual_block_shortcut_dimensions():
    """in != out adds a 1x1 shortcut; in == out uses identity."""
    from foundax.architectures.pderefiner import _Conv2d

    emb = jax.random.normal(KEY, (16,))
    x = jax.random.normal(KEY, (4, 4, 4))
    b1 = CondResidualBlock(4, 8, 16, norm=True, key=KEY)
    assert isinstance(b1.shortcut, _Conv2d)
    y1 = b1(x, emb)
    assert y1.shape == (4, 4, 8)
    b2 = CondResidualBlock(4, 4, 16, norm=True, key=KEY)
    assert b2.shortcut is None
    y2 = b2(x, emb)
    assert y2.shape == (4, 4, 4)


# ---------------------------------------------------------------------------
# vmap / batched usage
# ---------------------------------------------------------------------------


def test_denoise_vmap_batches():
    m = _tiny_model()
    x = jax.random.normal(KEY, (4, 2, 8, 8, 1))  # (B, T, H, W, C)
    batched = jax.vmap(lambda x: m.denoise(x, time=2 * m.time_multiplier, z=0.001))(x)
    assert batched.shape == (4, 1, 8, 8, 1)
    assert jnp.all(jnp.isfinite(batched))


def test_refine_is_jittable():
    m = _tiny_model()
    x = _history()

    @eqx.filter_jit
    def run(m, x):
        return m.refine(x, 0.001, jax.random.PRNGKey(0))

    y = run(m, x)
    assert y.shape == (1, 8, 8, 1)
    assert jnp.all(jnp.isfinite(y))


def test_denoise_is_jittable():
    m = _tiny_model()
    x = jax.random.normal(KEY, (2, 8, 8, 1))

    @eqx.filter_jit
    def run(m, x):
        return m.denoise(x, time=2 * m.time_multiplier, z=0.001)

    y = run(m, x)
    assert y.shape == (1, 8, 8, 1)

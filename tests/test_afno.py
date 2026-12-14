"""Structural unit tests for the standalone AFNO (foundax.architectures.afno).

These tests are pure foundax (no torch, no oracle repo): the numerical
parity against the NVlabs AFNO-transformer reference and the
self-consistency check against the in-house jax_dpot AFNO2D live in
``scripts/compare_afno.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from foundax.architectures.afno import (
    AFNO2D,
    Block,
    afno2d,
    soft_shrink,
)

KEY = jax.random.PRNGKey(0)


# ---------------------------------------------------------------------------
# soft_shrink
# ---------------------------------------------------------------------------


def test_soft_shrink_matches_formula():
    x = jnp.linspace(-1.0, 1.0, 9, dtype=jnp.float32)
    thr = 0.3
    expected = jnp.sign(x) * jnp.maximum(jnp.abs(x) - thr, 0.0)
    assert jnp.allclose(soft_shrink(x, thr), expected, atol=1e-6)


def test_soft_shrink_zero_threshold_is_identity():
    x = jax.random.normal(KEY, (5, 5, 8))
    assert jnp.array_equal(soft_shrink(x, 0.0), x)


# ---------------------------------------------------------------------------
# AFNO2D forward shapes and consistency
# ---------------------------------------------------------------------------


def _tiny_afno(**overrides):
    defaults = dict(width=16, num_blocks=4, modes=None, sparsity_threshold=0.0)
    defaults.update(overrides)
    return AFNO2D(**defaults, key=KEY)


def test_afno2d_unbatched_shape():
    x = jax.random.normal(KEY, (16, 16, 16))
    y = _tiny_afno()(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


def test_afno2d_batched_shape():
    x = jax.random.normal(KEY, (3, 16, 16, 16))
    y = _tiny_afno()(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


def test_afno2d_vmap_equals_batched():
    """jax.vmap of the unbatched call must equal the direct batched call."""
    m = _tiny_afno()
    x = jax.random.normal(KEY, (3, 16, 16, 16))
    direct = m(x)
    vmaped = jax.vmap(m)(x)
    assert jnp.allclose(direct, vmaped, atol=1e-6)


def test_afno2d_preserves_dtype():
    x = jax.random.normal(KEY, (8, 8, 16)).astype(jnp.float32)
    assert _tiny_afno()(x).dtype == jnp.float32


def test_afno2d_modes_truncation_differs_from_all_modes():
    m_all = _tiny_afno(modes=None)
    m_2 = _tiny_afno(modes=2)
    x = jax.random.normal(KEY, (16, 16, 16))
    y_all = m_all(x)
    y_2 = m_2(x)
    assert y_2.shape == y_all.shape
    # Truncating modes changes the output (and keeps it finite).
    assert jnp.all(jnp.isfinite(y_2))
    assert not jnp.allclose(y_all, y_2, atol=1e-3)


def test_afno2d_sparsity_threshold_runs():
    m = _tiny_afno(sparsity_threshold=0.01)
    x = jax.random.normal(KEY, (12, 12, 16))
    y = m(x)
    assert jnp.all(jnp.isfinite(y))
    # Softshrink zeros out many small spectral entries; output still finite.
    m0 = _tiny_afno(sparsity_threshold=0.0)
    assert not jnp.allclose(y, m0(x), atol=1e-3)


def test_afno2d_relu_activation_via_factory():
    m = afno2d(width=16, num_blocks=4, act="relu", key=KEY)
    x = jax.random.normal(KEY, (16, 16, 16))
    assert jnp.all(jnp.isfinite(m(x)))


def test_afno2d_invalid_num_blocks_raises():
    with pytest.raises(ValueError, match="divisible"):
        AFNO2D(width=16, num_blocks=5, key=KEY)


# ---------------------------------------------------------------------------
# Small hand-rolled reference (no torch): guards the forward math
# ---------------------------------------------------------------------------


def _reference_forward(m, x):
    """Independent re-implementation of the AFNO2D forward for a 1-sample input.

    Mirrors the NVlabs formula: rfft2 → block-diagonal complex mix (with
    the module's activation) → softshrink → irfft2 (with the Hermitian
    projection, as in the module) → residual.  Used to catch accidental
    math drift in the module.
    """
    from foundax.architectures.common import irfftn_hermitian

    x = x[None] if x.ndim == 3 else x
    b, h, w, c = x.shape
    block_size = c // m.num_blocks
    fft = jnp.fft.rfft2(x, axes=(1, 2), norm="ortho").reshape(
        b, h, w // 2 + 1, m.num_blocks, block_size
    )
    kh = h if m.modes is None else min(m.modes, h)
    kw = w // 2 + 1 if m.modes is None else min(m.modes, w // 2 + 1)
    re, im = fft[:, :kh, :kw].real, fft[:, :kh, :kw].imag
    o1r = m.act(
        jnp.einsum("...bi,bio->...bo", re, m.w1[0])
        - jnp.einsum("...bi,bio->...bo", im, m.w1[1])
        + m.b1[0]
    )
    o1i = m.act(
        jnp.einsum("...bi,bio->...bo", im, m.w1[0])
        + jnp.einsum("...bi,bio->...bo", re, m.w1[1])
        + m.b1[1]
    )
    o2r = (
        jnp.einsum("...bi,bio->...bo", o1r, m.w2[0])
        - jnp.einsum("...bi,bio->...bo", o1i, m.w2[1])
        + m.b2[0]
    )
    o2i = (
        jnp.einsum("...bi,bio->...bo", o1i, m.w2[0])
        + jnp.einsum("...bi,bio->...bo", o1r, m.w2[1])
        + m.b2[1]
    )
    if m.sparsity_threshold > 0:
        o2r = soft_shrink(o2r, m.sparsity_threshold)
        o2i = soft_shrink(o2i, m.sparsity_threshold)
    mixed = jnp.zeros(fft.shape, dtype=jnp.complex64)
    mixed = mixed.at[:, :kh, :kw].set(o2r + 1j * o2i)
    out = irfftn_hermitian(
        mixed.reshape(b, h, w // 2 + 1, c), s=(h, w), axes=(1, 2), norm="ortho"
    )
    return (out + x)[0]


def test_afno2d_matches_hand_rolled_reference():
    m = _tiny_afno(modes=8, sparsity_threshold=0.01, act=jax.nn.relu)
    x = jax.random.normal(KEY, (20, 24, 16))
    module_out = m(x)
    ref_out = _reference_forward(m, x)
    assert module_out.shape == ref_out.shape
    assert jnp.allclose(module_out, ref_out, atol=1e-5)


# ---------------------------------------------------------------------------
# Block wrapper
# ---------------------------------------------------------------------------


def _tiny_block(**overrides):
    defaults = dict(width=16, n_blocks=4, mlp_ratio=2.0)
    defaults.update(overrides)
    return Block(**defaults, key=KEY)


def test_block_unbatched_shape():
    x = jax.random.normal(KEY, (8, 8, 16))
    y = _tiny_block()(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


def test_block_batched_shape():
    x = jax.random.normal(KEY, (2, 8, 8, 16))
    y = _tiny_block()(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


def test_block_double_skip_off_runs():
    x = jax.random.normal(KEY, (8, 8, 16))
    y = _tiny_block(double_skip=False)(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


def test_block_invalid_mixing_type_raises():
    with pytest.raises(ValueError, match="mixing_type"):
        Block(mixing_type="fno", width=16, n_blocks=4, key=KEY)


# ---------------------------------------------------------------------------
# Gradient flow and JIT
# ---------------------------------------------------------------------------


def test_gradient_flows_through_afno2d():
    m = _tiny_afno()
    x = jax.random.normal(KEY, (8, 8, 16))
    yt = jax.random.normal(KEY, (8, 8, 16))

    def loss(model):
        return jnp.mean((model(x) - yt) ** 2)

    grads = eqx.filter_grad(loss)(m)
    assert jnp.all(jnp.isfinite(grads.w1))
    assert jnp.all(jnp.isfinite(grads.b1))
    assert jnp.all(jnp.isfinite(grads.w2))
    assert jnp.all(jnp.isfinite(grads.b2))


def test_jit_compatibility():
    m = _tiny_afno()

    @eqx.filter_jit
    def fwd(model, x):
        return model(x)

    x = jax.random.normal(KEY, (16, 16, 16))
    y = fwd(m, x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def test_factory_afno2d_defaults():
    m = afno2d(key=KEY)
    assert isinstance(m, AFNO2D)
    assert m.width == 32
    assert m.num_blocks == 8
    assert m.modes is None
    x = jax.random.normal(KEY, (16, 16, 32))
    assert jnp.all(jnp.isfinite(m(x)))


def test_factory_afno2d_kwargs():
    m = afno2d(
        width=16,
        num_blocks=4,
        modes=8,
        hidden_size_factor=2,
        sparsity_threshold=0.01,
        act="gelu",
        key=KEY,
    )
    x = jax.random.normal(KEY, (16, 16, 16))
    y = m(x)
    assert y.shape == x.shape
    assert jnp.all(jnp.isfinite(y))

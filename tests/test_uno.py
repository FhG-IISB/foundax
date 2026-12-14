import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from foundax.architectures.uno import (
    uno,
    uno1d,
    uno2d,
    uno3d,
)


KEY = jax.random.PRNGKey(0)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _uno_cfg(n_dim, **overrides):
    cfg = dict(
        hidden_channels=16,
        lifting_channels=64,
        projection_channels=64,
        n_layers=4,
        uno_out_channels=[16, 16, 32, 48],
    )
    if n_dim == 1:
        cfg["uno_n_modes"] = [[16], [16], [16], [16]]
        cfg["uno_scalings"] = [[1.0], [0.5], [1.0], [2.0]]
    elif n_dim == 2:
        cfg["uno_n_modes"] = [[8, 8], [8, 8], [8, 8], [8, 8]]
        cfg["uno_scalings"] = [[1.0, 1.0], [0.5, 0.5], [1.0, 1.0], [2.0, 2.0]]
    else:
        cfg["uno_n_modes"] = [[6, 6, 6], [6, 6, 6], [6, 6, 6], [6, 6, 6]]
        cfg["uno_scalings"] = [
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
        ]
    cfg.update(overrides)
    return cfg


def _input(n_dim, seed=0):
    k = jax.random.PRNGKey(seed)
    if n_dim == 1:
        return jax.random.normal(k, (24, 2))
    if n_dim == 2:
        return jax.random.normal(k, (16, 16, 2))
    return jax.random.normal(k, (12, 12, 12, 2))


def _model(n_dim, key=KEY, **overrides):
    return uno(
        in_features=2,
        out_features=1,
        n_dim=n_dim,
        key=key,
        **_uno_cfg(n_dim, **overrides),
    )


# ---------------------------------------------------------------------------
# Factories and forward pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_dim", [1, 2, 3])
def test_factory_forward_shape_and_finite(n_dim):
    model = _model(n_dim)
    x = _input(n_dim)
    y = model(x)
    assert y.shape == (*x.shape[:-1], 1)
    assert jnp.all(jnp.isfinite(y))


@pytest.mark.parametrize("n_dim", [1, 2, 3])
def test_uno_nd_factories(n_dim):
    factory = {1: uno1d, 2: uno2d, 3: uno3d}[n_dim]
    model = factory(2, 1, key=KEY, **_uno_cfg(n_dim))
    y = model(_input(n_dim))
    assert y.shape[-1] == 1
    assert jnp.all(jnp.isfinite(y))


def test_uno_invalid_dim_raises():
    with pytest.raises(ValueError, match="n_dim"):
        uno(2, 1, n_dim=4, key=KEY)


def test_invalid_channel_dims_raise():
    # soft-gating requires every block's in == out channels
    with pytest.raises(ValueError, match="in_channels == out_channels"):
        _model(2, uno_out_channels=[16, 16, 32, 32])


def test_odd_full_axis_modes_raise():
    with pytest.raises(ValueError, match="even"):
        _model(2, uno_n_modes=[[7, 8], [7, 8], [7, 8], [7, 8]])


def test_identity_scalings_no_resample():
    """All-identity scalings must still run (no resolution change anywhere)."""
    cfg = _uno_cfg(2)
    cfg["uno_scalings"] = [[1.0, 1.0]] * 4
    model = uno2d(2, 1, key=KEY, **cfg)
    y = model(_input(2))
    assert y.shape == (16, 16, 1)
    assert jnp.all(jnp.isfinite(y))


# ---------------------------------------------------------------------------
# U-shape: horizontal skips connect the right layer widths
# ---------------------------------------------------------------------------


def test_horizontal_skip_shapes():
    model = _model(2)
    assert len(model.horizontal_skips) == 4
    # default map {3: 0, 2: 1} stores skips at source layers 0 and 1
    assert model.horizontal_skips[0] is not None
    assert model.horizontal_skips[1] is not None
    assert model.horizontal_skips[2] is None
    assert model.horizontal_skips[3] is None
    # skip widths equal their source layer's output width
    assert model.horizontal_skips[0].weight.shape == (16, 16)
    assert model.horizontal_skips[1].weight.shape == (16, 16)


def test_end_to_end_scaling_factor():
    model = _model(2)
    assert model.end_to_end_scaling_factor == (1.0, 1.0)
    model = _model(2, uno_scalings=[[2.0, 1.0]] * 4)
    assert model.end_to_end_scaling_factor == (16.0, 1.0)


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------


def test_gradient_flows():
    model = _model(2)
    x = _input(2)
    yt = jax.random.normal(KEY, (16, 16, 1))
    grads = eqx.filter_grad(lambda m: jnp.mean((m(x) - yt) ** 2))(model)
    assert jnp.all(jnp.isfinite(grads.lifting.fcs[0].weight))
    assert jnp.all(jnp.isfinite(grads.blocks[0].conv_bias))
    assert jnp.all(jnp.isfinite(grads.projection.fcs[1].weight))


# ---------------------------------------------------------------------------
# JIT and vmap
# ---------------------------------------------------------------------------


def test_jit_compatibility():
    model = _model(2)
    x = _input(2)

    @eqx.filter_jit
    def fwd(m, x):
        return m(x)

    y = fwd(model, x)
    assert y.shape == (16, 16, 1)
    assert jnp.all(jnp.isfinite(y))


def test_vmap_batch():
    model = _model(2)
    x = jax.random.normal(KEY, (3, 16, 16, 2))
    y = jax.vmap(model)(x)
    assert y.shape == (3, 16, 16, 1)
    assert jnp.all(jnp.isfinite(y))


# ---------------------------------------------------------------------------
# Serialisation round-trip (weight transfer must be pytree-stable)
# ---------------------------------------------------------------------------


def test_serialization_roundtrip(tmp_path):
    model = _model(3)
    path = tmp_path / "uno.eqx"
    eqx.tree_serialise_leaves(path, model)
    loaded = eqx.tree_deserialise_leaves(path, _model(3))
    x = _input(3)
    assert jnp.allclose(model(x), loaded(x), atol=1e-6)

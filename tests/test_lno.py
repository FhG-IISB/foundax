import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from foundax.architectures.lno import (
    LNO1d,
    LNO2d,
    LNO3d,
    PR1d,
    PR2d,
    PR3d,
    InstanceNorm2d,
    InstanceNorm3d,
    lno1d,
    lno2d,
    lno3d,
)


KEY = jax.random.PRNGKey(0)


def _tiny_model(**kwargs):
    defaults = dict(in_channels=1, width=8, modes1=2, modes2=2, modes3=2)
    defaults.update(kwargs)
    return LNO3d(key=KEY, **defaults)


def _tiny_model_1d(**kwargs):
    defaults = dict(in_channels=1, width=8, modes1=4)
    defaults.update(kwargs)
    return LNO1d(key=KEY, **defaults)


def _tiny_model_2d(**kwargs):
    defaults = dict(in_channels=1, width=8, modes1=3, modes2=2)
    defaults.update(kwargs)
    return LNO2d(key=KEY, **defaults)


def _input(shape=(8, 6, 7), channels=1, seed=0):
    return jax.random.normal(jax.random.PRNGKey(seed), shape + (channels,))


def _input_1d(shape=(64,), channels=1, seed=0):
    return jax.random.normal(jax.random.PRNGKey(seed), shape + (channels,))


def _input_2d(shape=(8, 8), channels=1, seed=0):
    return jax.random.normal(jax.random.PRNGKey(seed), shape + (channels,))


# ---------------------------------------------------------------------------
# InstanceNorm3d
# ---------------------------------------------------------------------------


def test_instance_norm_matches_formula():
    """Per-(sample, channel) normalization over the last 3 axes, biased variance."""
    x = jax.random.normal(KEY, (2, 3, 4, 5, 6))
    norm = InstanceNorm3d()
    y = norm(x)
    mean = jnp.mean(x, axis=(-3, -2, -1), keepdims=True)
    var = jnp.var(x, axis=(-3, -2, -1), keepdims=True)
    expected = (x - mean) / jnp.sqrt(var + 1e-5)
    assert jnp.allclose(y, expected, atol=1e-6)


def test_instance_norm_eps_used():
    x = jnp.zeros((1, 1, 2, 2, 2))
    y = InstanceNorm3d()(x)
    assert jnp.allclose(y, 0.0)


# ---------------------------------------------------------------------------
# PR3d (Laplace layer)
# ---------------------------------------------------------------------------


def test_pr3d_shape_and_finite():
    layer = PR3d(4, 4, 2, 3, 2, key=KEY)
    x = jax.random.normal(KEY, (2, 4, 8, 8, 8))
    tt = jnp.linspace(0.0, 1.0, 8)
    tx = jnp.linspace(0.0, 1.0, 8)
    ty = jnp.linspace(0.0, 1.0, 8)
    y = layer(x, tt, tx, ty)
    assert y.shape == (2, 4, 8, 8, 8)
    assert jnp.all(jnp.isfinite(y))


def test_pr3d_requires_square_channels():
    with pytest.raises(ValueError, match="in_channels == out_channels"):
        PR3d(4, 6, 2, 3, 2, key=KEY)


def test_pr3d_complex_params():
    layer = PR3d(4, 4, 2, 3, 2, key=KEY)
    assert layer.pole1.dtype == jnp.complex64
    assert layer.residue.shape == (4, 4, 2, 3, 2)
    assert jnp.all(jnp.iscomplexobj(layer.pole1))


# ---------------------------------------------------------------------------
# Full LNO3d model — forward pass
# ---------------------------------------------------------------------------


def test_lno3d_output_shape_and_finite():
    model = _tiny_model()
    out = model(_input())
    assert out.shape == (8, 6, 7, 1)
    assert jnp.all(jnp.isfinite(out))


def test_lno3d_3d_input_single_channel():
    model = _tiny_model()
    out = model(_input(shape=(8, 6, 7))[:, :, :, 0])
    assert out.shape == (8, 6, 7, 1)


def test_lno3d_multichannel():
    model = _tiny_model(in_channels=3, out_channels=2)
    out = model(_input(channels=3))
    assert out.shape == (8, 6, 7, 2)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def test_factory_lno3d():
    model = lno3d(width=8, modes=(2, 3, 2), key=KEY)
    out = model(_input(shape=(6, 8, 5)))
    assert out.shape == (6, 8, 5, 1)
    assert jnp.all(jnp.isfinite(out))


def test_factory_defaults_match_upstream_example():
    model = lno3d(key=KEY)
    # upstream shallow-water example: width=64, modes=(4, 2, 2), hidden decoder 64
    assert model.width == 64
    assert (model.modes1, model.modes2, model.modes3) == (4, 2, 2)
    assert model.hidden == 64


# ---------------------------------------------------------------------------
# Gradient flow (incl. complex poles/residues)
# ---------------------------------------------------------------------------


def test_gradient_flows():
    model = _tiny_model()
    x = _input()
    yt = jax.random.normal(KEY, (8, 6, 7, 1))

    def loss(m):
        return jnp.mean((m(x) - yt) ** 2)

    grads = eqx.filter_grad(loss)(model)
    assert jnp.all(jnp.isfinite(grads.fc0.weight))
    assert jnp.all(jnp.isfinite(grads.convs[0].pole1))
    assert jnp.all(jnp.isfinite(grads.convs[0].residue))
    assert jnp.all(jnp.isfinite(grads.ws[0].weight))
    assert jnp.all(jnp.isfinite(grads.fc1.weight))


# ---------------------------------------------------------------------------
# JIT
# ---------------------------------------------------------------------------


def test_jit_compatibility():
    model = _tiny_model()
    x = _input()

    @eqx.filter_jit
    def fwd(m, xin):
        return m(xin)

    out = fwd(model, x)
    assert out.shape == (8, 6, 7, 1)
    assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# vmap batching
# ---------------------------------------------------------------------------


def test_vmap_batch():
    model = _tiny_model()
    x_batch = jax.random.normal(KEY, (3, 8, 6, 7, 1))
    out = jax.vmap(model)(x_batch)
    assert out.shape == (3, 8, 6, 7, 1)
    assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# InstanceNorm2d
# ---------------------------------------------------------------------------


def test_instance_norm2d_matches_formula():
    """Per-(sample, channel) normalization over the last 2 axes, biased variance."""
    x = jax.random.normal(KEY, (2, 3, 4, 5))
    norm = InstanceNorm2d()
    y = norm(x)
    mean = jnp.mean(x, axis=(-2, -1), keepdims=True)
    var = jnp.var(x, axis=(-2, -1), keepdims=True)
    expected = (x - mean) / jnp.sqrt(var + 1e-5)
    assert jnp.allclose(y, expected, atol=1e-6)


def test_instance_norm2d_eps_used():
    x = jnp.zeros((1, 1, 2, 2))
    y = InstanceNorm2d()(x)
    assert jnp.allclose(y, 0.0)


# ---------------------------------------------------------------------------
# PR1d (1-D Laplace layer)
# ---------------------------------------------------------------------------


def test_pr1d_shape_and_finite():
    layer = PR1d(4, 4, 3, key=KEY)
    x = jax.random.normal(KEY, (2, 4, 8))  # (B, in, T)
    t = jnp.linspace(0.0, 1.0, 8)
    y = layer(x, t)
    assert y.shape == (2, 4, 8)
    assert jnp.all(jnp.isfinite(y))


def test_pr1d_requires_square_channels():
    with pytest.raises(ValueError, match="in_channels == out_channels"):
        PR1d(4, 6, 3, key=KEY)


def test_pr1d_complex_params():
    layer = PR1d(4, 4, 3, key=KEY)
    assert layer.pole.dtype == jnp.complex64
    assert layer.residue.shape == (4, 4, 3)
    assert jnp.all(jnp.iscomplexobj(layer.pole))


# ---------------------------------------------------------------------------
# PR2d (2-D Laplace layer)
# ---------------------------------------------------------------------------


def test_pr2d_shape_and_finite():
    layer = PR2d(4, 4, 2, 3, key=KEY)
    x = jax.random.normal(KEY, (2, 4, 8, 10))  # (B, in, X, Y)
    tx = jnp.linspace(0.0, 1.0, 10)  # time grid (length Y)
    ty = jnp.linspace(0.0, 1.0, 8)  # location grid (length X)
    y = layer(x, tx, ty)
    assert y.shape == (2, 4, 8, 10)
    assert jnp.all(jnp.isfinite(y))


def test_pr2d_requires_square_channels():
    with pytest.raises(ValueError, match="in_channels == out_channels"):
        PR2d(4, 6, 2, 3, key=KEY)


def test_pr2d_complex_params():
    layer = PR2d(4, 4, 2, 3, key=KEY)
    assert layer.pole1.dtype == jnp.complex64
    assert layer.pole2.dtype == jnp.complex64
    assert layer.residue.shape == (4, 4, 2, 3)
    assert jnp.all(jnp.iscomplexobj(layer.residue))


# ---------------------------------------------------------------------------
# LNO1d model
# ---------------------------------------------------------------------------


def test_lno1d_output_shape_and_finite():
    model = _tiny_model_1d()
    out = model(_input_1d())
    assert out.shape == (64, 1)
    assert jnp.all(jnp.isfinite(out))


def test_lno1d_1d_input_single_channel():
    model = _tiny_model_1d()
    out = model(_input_1d()[:, 0])
    assert out.shape == (64, 1)


def test_lno1d_multichannel():
    model = _tiny_model_1d(in_channels=3, out_channels=2)
    out = model(_input_1d(channels=3))
    assert out.shape == (64, 2)


def test_lno1d_grid_and_tanh_variants():
    """Grid-appending (Pendulum/Lorenz) and tanh (Lorenz) variants run."""
    model = _tiny_model_1d(use_grid=True)
    out = model(_input_1d())
    assert out.shape == (64, 1)
    assert jnp.all(jnp.isfinite(out))
    model2 = _tiny_model_1d(use_grid=True, activation="tanh")
    out2 = model2(_input_1d())
    assert jnp.all(jnp.isfinite(out2))


def test_lno1d_invalid_activation():
    with pytest.raises(ValueError, match="activation"):
        LNO1d(in_channels=1, width=8, modes1=4, activation="relu", key=KEY)


def test_lno1d_gradient_flows():
    model = _tiny_model_1d()
    x = _input_1d()
    yt = jax.random.normal(KEY, (64, 1))

    def loss(m):
        return jnp.mean((m(x) - yt) ** 2)

    grads = eqx.filter_grad(loss)(model)
    assert jnp.all(jnp.isfinite(grads.fc0.weight))
    assert jnp.all(jnp.isfinite(grads.conv0.pole))
    assert jnp.all(jnp.isfinite(grads.conv0.residue))
    assert jnp.all(jnp.isfinite(grads.w0.weight))
    assert jnp.all(jnp.isfinite(grads.fc1.weight))


def test_lno1d_jit_compatibility():
    model = _tiny_model_1d()
    x = _input_1d()

    @eqx.filter_jit
    def fwd(m, xin):
        return m(xin)

    out = fwd(model, x)
    assert out.shape == (64, 1)
    assert jnp.all(jnp.isfinite(out))


def test_lno1d_vmap_batch():
    model = _tiny_model_1d()
    x_batch = jax.random.normal(KEY, (3, 64, 1))
    out = jax.vmap(model)(x_batch)
    assert out.shape == (3, 64, 1)
    assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# LNO2d model
# ---------------------------------------------------------------------------


def test_lno2d_output_shape_and_finite():
    model = _tiny_model_2d()
    out = model(_input_2d())
    assert out.shape == (8, 8, 1)
    assert jnp.all(jnp.isfinite(out))


def test_lno2d_2d_input_single_channel():
    model = _tiny_model_2d()
    out = model(_input_2d()[:, :, 0])
    assert out.shape == (8, 8, 1)


def test_lno2d_multichannel():
    model = _tiny_model_2d(in_channels=3, out_channels=2)
    out = model(_input_2d(channels=3))
    assert out.shape == (8, 8, 2)


def test_lno2d_gradient_flows():
    model = _tiny_model_2d()
    x = _input_2d()
    yt = jax.random.normal(KEY, (8, 8, 1))

    def loss(m):
        return jnp.mean((m(x) - yt) ** 2)

    grads = eqx.filter_grad(loss)(model)
    assert jnp.all(jnp.isfinite(grads.fc0.weight))
    assert jnp.all(jnp.isfinite(grads.conv0.pole1))
    assert jnp.all(jnp.isfinite(grads.conv0.residue))
    assert jnp.all(jnp.isfinite(grads.w0.weight))
    assert jnp.all(jnp.isfinite(grads.fc1.weight))


def test_lno2d_jit_compatibility():
    model = _tiny_model_2d()
    x = _input_2d()

    @eqx.filter_jit
    def fwd(m, xin):
        return m(xin)

    out = fwd(model, x)
    assert out.shape == (8, 8, 1)
    assert jnp.all(jnp.isfinite(out))


def test_lno2d_vmap_batch():
    model = _tiny_model_2d()
    x_batch = jax.random.normal(KEY, (3, 8, 8, 1))
    out = jax.vmap(model)(x_batch)
    assert out.shape == (3, 8, 8, 1)
    assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# Factories (1-D / 2-D)
# ---------------------------------------------------------------------------


def test_factory_lno1d():
    model = lno1d(width=8, modes=16, key=KEY)
    out = model(_input_1d(shape=(48,)))
    assert out.shape == (48, 1)
    assert jnp.all(jnp.isfinite(out))


def test_factory_lno1d_defaults_match_upstream_duffing():
    model = lno1d(key=KEY)
    # upstream 1D_Duffing_c0 example: width=4, modes=16, no grid, sin, hidden 128
    assert model.width == 4
    assert model.modes1 == 16
    assert model.use_grid is False
    assert model.activation == "sin"
    assert model.hidden == 128


def test_factory_lno2d():
    model = lno2d(width=8, modes=(3, 2), key=KEY)
    out = model(_input_2d(shape=(10, 12)))
    assert out.shape == (10, 12, 1)
    assert jnp.all(jnp.isfinite(out))


def test_factory_lno2d_defaults_match_upstream_beam():
    model = lno2d(key=KEY)
    # upstream 2D_Beam example: width=16, modes=(4, 4), hidden 128
    assert model.width == 16
    assert (model.modes1, model.modes2) == (4, 4)
    assert model.hidden == 128

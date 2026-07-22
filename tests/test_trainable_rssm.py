import importlib
import sys
from pathlib import Path
from typing import Any, cast

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from shift_dreamer.trainable_adapter import TrainableAdapterConfig
from shift_dreamer.trainable_rssm import make_trainable_rssm_class

UPSTREAM = Path(__file__).parents[1] / "third_party" / "dreamerv3_upstream"
sys.path.insert(0, str(UPSTREAM))
upstream_rssm = importlib.import_module("dreamerv3.rssm")
nn = importlib.import_module("embodied.jax.nets")


def make_models():
    act_space = {"action": elements.Space(np.float32, (2,))}
    kwargs = {
        "deter": 8,
        "hidden": 16,
        "stoch": 2,
        "classes": 4,
        "blocks": 2,
        "dynlayers": 1,
        "imglayers": 1,
        "obslayers": 1,
    }
    base = cast(Any, upstream_rssm.RSSM)(act_space, **kwargs, name="dyn")
    adapter_config = TrainableAdapterConfig(
        capacity=2, feature_dim=8, rank=2
    )
    derived_class = make_trainable_rssm_class(
        upstream_rssm.RSSM, adapter_config
    )
    assert derived_class.__annotations__ == upstream_rssm.RSSM.__annotations__
    assert derived_class._defaults == upstream_rssm.RSSM._defaults
    derived = cast(Any, derived_class)(act_space, **kwargs, name="dyn")
    return base, derived


def inputs():
    dtype = nn.COMPUTE_DTYPE
    deter = jnp.arange(16, dtype=dtype).reshape(2, 8) / 10
    stoch = jax.nn.one_hot(
        jnp.asarray([[0, 1], [2, 3]]), 4, dtype=dtype
    )
    action = jnp.asarray([[0.2, -0.3], [0.5, 0.1]], dtype)
    route = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype)
    return deter, stoch, action, route


def initialize():
    base, derived = make_models()
    deter, stoch, action, route = inputs()
    base_params = nj.init(base._core)({}, deter, stoch, action, seed=0)
    derived_params = nj.init(derived._core)(
        {}, deter, stoch, action, route, False, seed=0
    )
    return (
        base, derived, base_params, derived_params,
        deter, stoch, action, route,
    )


def test_trainable_rssm_is_exact_upstream_parity_when_disabled() -> None:
    (
        base, derived, base_params, derived_params,
        deter, stoch, action, route,
    ) = initialize()
    for key, value in base_params.items():
        np.testing.assert_array_equal(derived_params[key], value)

    _, base_output = cast(Any, nj.pure(base._core))(
        base_params, deter, stoch, action
    )
    pure_derived = cast(Any, nj.pure(derived._core))
    _, disabled = pure_derived(
        derived_params, deter, stoch, action, route, False
    )
    _, enabled = pure_derived(
        derived_params, deter, stoch, action, route, True
    )

    np.testing.assert_array_equal(disabled, base_output)
    np.testing.assert_array_equal(enabled, base_output)


def test_trainable_rssm_adapter_up_receives_gradient() -> None:
    (
        _base, derived, _base_params, params,
        deter, stoch, action, route,
    ) = initialize()
    pure_derived = cast(Any, nj.pure(derived._core))

    def loss(state):
        _, output = pure_derived(
            state, deter, stoch, action, route, True
        )
        return jnp.square(output).mean()

    grads = jax.grad(loss)(params)

    assert grads["dyn/adapter/up"].shape == (2, 2, 8)
    assert float(jnp.linalg.norm(grads["dyn/adapter/up"])) > 0


def test_trainable_rssm_core_is_jittable_with_static_route() -> None:
    (
        _base, derived, _base_params, params,
        deter, stoch, action, route,
    ) = initialize()
    pure_derived = cast(Any, nj.pure(derived._core))
    run = jax.jit(
        lambda state, weights: pure_derived(
            state, deter, stoch, action, weights, True
        )
    )

    _, output = run(params, route)

    assert output.shape == deter.shape


def test_trainable_rssm_default_zero_route_is_jitted_upstream_parity() -> None:
    base, derived = make_models()
    deter, stoch, action, _route = inputs()
    base_params = nj.init(base._core)({}, deter, stoch, action, seed=0)
    derived_params = nj.init(derived._core)(
        {}, deter, stoch, action, seed=0
    )
    pure_base = cast(Any, nj.pure(base._core))
    pure_derived = cast(Any, nj.pure(derived._core))
    run_base = jax.jit(
        lambda state: pure_base(state, deter, stoch, action)
    )
    run_derived = jax.jit(
        lambda state: pure_derived(state, deter, stoch, action)
    )

    _, base_output = run_base(base_params)
    _, derived_output = run_derived(derived_params)

    np.testing.assert_array_equal(derived_output, base_output)

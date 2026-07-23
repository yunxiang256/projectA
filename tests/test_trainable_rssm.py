import importlib
import sys
from functools import partial
from pathlib import Path
from typing import Any, cast

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from shift_dreamer.trainable_adapter import TrainableAdapterConfig
from shift_dreamer.trainable_rssm import (
    make_trainable_rssm_class,
    validate_dense_route,
)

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


def make_sequence_inputs():
    _base, derived = make_models()
    dtype = nn.COMPUTE_DTYPE
    _, carry = cast(Any, nj.pure(derived.initial))({}, 2)
    tokens = jnp.arange(30, dtype=dtype).reshape(2, 3, 5) / 10
    actions = {
        "action": jnp.asarray(
            [[[0.2, -0.3], [0.5, 0.1], [0.1, 0.2]],
             [[-0.2, 0.3], [0.2, 0.4], [0.4, -0.1]]],
            dtype,
        )
    }
    reset = jnp.asarray([[True, False, False], [True, False, False]])
    routes = jnp.asarray(
        [[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
         [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]],
        dtype,
    )
    return derived, carry, tokens, actions, reset, routes


def test_trainable_rssm_initial_and_entry_space_include_static_route() -> None:
    _base, derived = make_models()
    _, carry = cast(Any, nj.pure(derived.initial))({}, 2)

    assert carry["adapter_route"].shape == (2, 2)
    assert np.all(carry["adapter_route"] == 0)
    assert derived.entry_space["adapter_route"].shape == (2,)


def test_trainable_rssm_observe_masks_reset_and_aligns_sequence_routes() -> None:
    derived, carry, tokens, actions, reset, routes = make_sequence_inputs()
    params = nj.init(derived.observe)(
        {}, carry, tokens, actions, reset, False, route=routes, seed=0
    )
    pure_observe = cast(Any, nj.pure(derived.observe))
    _, (new_carry, entries, _feat) = pure_observe(
        params, carry, tokens, actions, reset, False, route=routes, seed=0
    )

    expected_routes = routes.at[:, 0].set(0)
    np.testing.assert_array_equal(entries["adapter_route"], expected_routes)
    np.testing.assert_array_equal(
        new_carry["adapter_route"], routes[:, -1]
    )

    reset_routes = routes.at[:, 0].set(0)
    _, (reset_carry, reset_entries, _reset_feat) = pure_observe(
        params, carry, tokens, actions, reset, False, route=reset_routes, seed=0
    )
    np.testing.assert_array_equal(reset_entries["adapter_route"][:, 0], 0)
    np.testing.assert_array_equal(
        reset_carry["adapter_route"], reset_routes[:, -1]
    )


def test_trainable_rssm_imagination_keeps_start_route_fixed() -> None:
    derived, carry, _tokens, actions, _reset, _routes = make_sequence_inputs()
    route = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], nn.COMPUTE_DTYPE)
    carry = {**carry, "adapter_route": route}
    imagine = partial(derived.imagine, length=3)
    params = nj.init(imagine)(
        {}, carry, actions, training=False, seed=0
    )
    pure_imagine = cast(Any, nj.pure(imagine))
    _, (_new_carry, feat, _acts) = pure_imagine(
        params, carry, actions, training=False, seed=0
    )

    assert feat["adapter_route"].shape == (2, 3, 2)
    np.testing.assert_array_equal(
        feat["adapter_route"],
        jnp.broadcast_to(route[:, None, :], (2, 3, 2)),
    )


def test_validate_dense_route_rejects_nonfinite_and_unnormalized() -> None:
    validate_dense_route(np.asarray([[0.0, 0.0], [1.0, 0.0]]), 2)

    with np.testing.assert_raises_regex(ValueError, "finite"):
        validate_dense_route(np.asarray([[np.nan, 0.0]]), 2)
    with np.testing.assert_raises_regex(ValueError, "normalized"):
        validate_dense_route(np.asarray([[0.2, 0.2]]), 2)


def test_trainable_rssm_public_observe_rejects_invalid_route() -> None:
    derived, carry, tokens, actions, reset, _routes = make_sequence_inputs()
    with np.testing.assert_raises_regex(ValueError, "finite"):
        derived.observe(
            carry, tokens, actions, reset, False,
            route=np.asarray([[[np.nan, 0.0], [0.0, 1.0], [1.0, 0.0]],
                              [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]],
                             np.float32),
        )


def test_trainable_rssm_truncate_rejects_missing_route() -> None:
    _base, derived = make_models()
    with np.testing.assert_raises_regex(ValueError, "missing adapter_route"):
        derived.truncate(
            {"deter": np.zeros((2, 1, 8)), "stoch": np.zeros((2, 1, 2, 4))}
        )

from typing import Any, cast

import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import pytest

from shift_dreamer.trainable_adapter import (
    TrainableAdapterConfig,
    TrainableLowRankBank,
)


def config() -> TrainableAdapterConfig:
    return TrainableAdapterConfig(capacity=2, feature_dim=4, rank=2)


def initialize():
    bank = cast(Any, TrainableLowRankBank)(config(), name="adapter")
    features = jnp.arange(8, dtype=jnp.float32).reshape(2, 4) + 1
    route = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], jnp.float32)
    params = nj.init(bank)({}, features, route, True, seed=0)
    return bank, params, features, route


def test_trainable_bank_has_static_shapes_and_exact_initial_identity() -> None:
    bank, params, features, route = initialize()

    assert params["adapter/down"].shape == (2, 4, 2)
    assert params["adapter/up"].shape == (2, 2, 4)
    pure_bank = cast(Any, nj.pure(bank))
    _, disabled = pure_bank(params, features, route, False)
    _, enabled = pure_bank(params, features, route, True)

    np.testing.assert_array_equal(disabled, features)
    np.testing.assert_array_equal(enabled, features)


def test_trainable_bank_up_parameter_receives_initial_gradient() -> None:
    bank, params, features, route = initialize()

    def loss(state):
        _, output = cast(Any, nj.pure(bank))(
            state, features, route, True
        )
        return jnp.square(output).mean()

    grads = jax.grad(loss)(params)

    assert float(jnp.linalg.norm(grads["adapter/up"])) > 0


def test_trainable_bank_rejects_wrong_route_width() -> None:
    bank, params, features, _ = initialize()

    with pytest.raises(ValueError, match="route shape"):
        cast(Any, nj.pure(bank))(
            params, features, jnp.ones((2, 3)), True
        )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"capacity": 1, "feature_dim": 4, "rank": 2}, "capacity"),
        ({"capacity": 2, "feature_dim": 0, "rank": 2}, "feature_dim"),
        ({"capacity": 2, "feature_dim": 4, "rank": 0}, "rank"),
    ],
)
def test_trainable_adapter_config_rejects_invalid_shapes(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        TrainableAdapterConfig(**kwargs)

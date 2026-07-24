
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from shift_dreamer.shift_sensitive_transition import (
    ShiftSensitiveConfig,
    action_conditioned_targets,
    auxiliary_losses,
    huber_loss,
    transition_feature,
)


class DummyShiftSensitiveModule:
    def __init__(self, enabled: bool) -> None:
        self.config = ShiftSensitiveConfig(enabled=enabled)

    def __call__(
        self, posterior: Any, action: Any, *args: Any, **kwargs: Any
    ) -> dict[str, jax.Array]:
        del action, args, kwargs
        target = jnp.asarray(posterior)
        zeros = jnp.zeros_like(target)
        return {"transition": zeros, "delta": zeros}

    transition = __call__
    delta = __call__
    predict = __call__


def test_shift_sensitive_config_defaults_and_validation() -> None:
    config = ShiftSensitiveConfig()

    assert config == ShiftSensitiveConfig(
        enabled=False,
        transition_weight=0.1,
        delta_weight=0.05,
        hidden_dim=128,
        rank=0,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"transition_weight": -0.1}, "transition_weight"),
        ({"delta_weight": -0.1}, "delta_weight"),
        ({"hidden_dim": 0}, "hidden_dim"),
        ({"rank": -1}, "rank"),
    ],
)
def test_shift_sensitive_config_rejects_invalid_hyperparameters(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ShiftSensitiveConfig(**kwargs)


def test_transition_feature_flattens_deterministically() -> None:
    deter = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    stoch = jnp.asarray(
        [[[5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0]]],
        dtype=jnp.float32,
    )

    flattened_a = transition_feature({"deter": deter, "stoch": stoch})
    flattened_b = transition_feature({"stoch": stoch, "deter": deter})

    np.testing.assert_array_equal(flattened_a, flattened_b)
    np.testing.assert_array_equal(
        flattened_a,
        jnp.asarray(
            [
                [1.0, 2.0, 5.0, 6.0, 7.0, 8.0],
                [3.0, 4.0, 9.0, 10.0, 11.0, 12.0],
            ],
            dtype=jnp.float32,
        ),
    )


def test_transition_feature_rejects_mismatched_batch_shapes() -> None:
    deter = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    stoch = jnp.asarray([[[5.0, 6.0], [7.0, 8.0]]], dtype=jnp.float32)

    with pytest.raises(ValueError, match="shape"):
        transition_feature({"deter": deter, "stoch": stoch})


def test_action_conditioned_targets_split_even_features_and_stop_gradient() -> None:
    posterior = jnp.asarray(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        dtype=jnp.float32,
    )

    left, right = action_conditioned_targets(posterior)

    np.testing.assert_array_equal(left, posterior[:, :2])
    np.testing.assert_array_equal(right, posterior[:, 2:])

    def total(value: jax.Array) -> jax.Array:
        first, second = action_conditioned_targets(value)
        return jnp.sum(first) + jnp.sum(second)

    gradient = jax.grad(total)(posterior)
    np.testing.assert_array_equal(gradient, jnp.zeros_like(posterior))


def test_action_conditioned_targets_rejects_odd_feature_dimensions() -> None:
    with pytest.raises(ValueError, match="even"):
        action_conditioned_targets(jnp.ones((2, 3), dtype=jnp.float32))


def test_huber_loss_matches_quadratic_and_linear_regions() -> None:
    prediction = jnp.asarray([0.25, 3.0], dtype=jnp.float32)
    target = jnp.asarray([0.0, 0.0], dtype=jnp.float32)

    np.testing.assert_allclose(
        huber_loss(prediction, target),
        jnp.asarray([0.03125, 2.5], dtype=jnp.float32),
    )


def test_auxiliary_losses_normalize_by_feature_count_and_mask() -> None:
    module = DummyShiftSensitiveModule(enabled=True)
    posterior = jnp.zeros((2, 4), dtype=jnp.float32)
    action = jnp.zeros((2, 2), dtype=jnp.float32)
    prior_next = jnp.ones((2, 4), dtype=jnp.float32)
    posterior_next = jnp.ones((2, 4), dtype=jnp.float32)
    mask = jnp.asarray([1.0, 0.0], dtype=jnp.float32)

    losses = auxiliary_losses(
        module, posterior, action, prior_next, posterior_next, mask
    )

    assert set(losses) == {"transition", "delta"}
    assert losses["transition"].shape == ()
    assert float(losses["transition"]) == pytest.approx(0.5)
    assert jnp.isfinite(losses["delta"])


def test_auxiliary_losses_stop_gradient_on_targets() -> None:
    module = DummyShiftSensitiveModule(enabled=True)
    posterior = jnp.zeros((2, 4), dtype=jnp.float32)
    action = jnp.zeros((2, 2), dtype=jnp.float32)
    prior_next = jnp.ones((2, 4), dtype=jnp.float32)
    posterior_next = jnp.full((2, 4), 2.0, dtype=jnp.float32)
    mask = jnp.ones((2,), dtype=jnp.float32)

    def total(prior: jax.Array, posterior_future: jax.Array) -> jax.Array:
        losses = auxiliary_losses(
            module, posterior, action, prior, posterior_future, mask
        )
        return losses["transition"] + losses["delta"]

    grad_prior, grad_posterior = jax.grad(total, argnums=(0, 1))(
        prior_next, posterior_next
    )

    np.testing.assert_array_equal(grad_prior, jnp.zeros_like(prior_next))
    np.testing.assert_array_equal(
        grad_posterior, jnp.zeros_like(posterior_next)
    )


def test_auxiliary_losses_return_exact_zero_when_disabled() -> None:
    module = DummyShiftSensitiveModule(enabled=False)
    posterior = jnp.zeros((2, 4), dtype=jnp.float32)
    action = jnp.zeros((2, 2), dtype=jnp.float32)
    prior_next = jnp.ones((2, 4), dtype=jnp.float32)
    posterior_next = jnp.full((2, 4), 2.0, dtype=jnp.float32)
    mask = jnp.ones((2,), dtype=jnp.float32)

    losses = auxiliary_losses(
        module, posterior, action, prior_next, posterior_next, mask
    )

    np.testing.assert_array_equal(losses["transition"], jnp.array(0.0))
    np.testing.assert_array_equal(losses["delta"], jnp.array(0.0))

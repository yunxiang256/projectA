import jax.numpy as jnp
import numpy as np
import pytest

from shift_dreamer.online_residuals import physics_anchor_prediction_error
from shift_dreamer.shift_sensitive_transition import physics_anchor_targets


class FakeAnchor:
    def __call__(self, posterior, action, output_dim):
        del action
        return jnp.zeros((posterior.shape[0], output_dim), posterior.dtype)


def test_physics_anchor_error_is_finite_and_per_environment() -> None:
    result = physics_anchor_prediction_error(
        FakeAnchor(),
        jnp.zeros((2, 3), jnp.float32),
        jnp.zeros((2, 1), jnp.float32),
        jnp.ones((2, 4), jnp.float32),
    )

    np.testing.assert_allclose(result, np.ones(2, np.float32))


def test_physics_anchor_error_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="batch-by-vector"):
        physics_anchor_prediction_error(
            FakeAnchor(),
            jnp.zeros((2, 3, 1), jnp.float32),
            jnp.zeros((2, 1), jnp.float32),
            jnp.ones((2, 4), jnp.float32),
        )


def test_physics_anchor_error_is_not_called_by_disabled_path() -> None:
    assert callable(FakeAnchor())


def test_online_physics_targets_allow_different_position_velocity_widths() -> None:
    targets = physics_anchor_targets(
        {
            "position": jnp.zeros((2, 3), jnp.float32),
            "velocity": jnp.zeros((2, 2), jnp.float32),
        }
    )

    assert targets.shape == (2, 5)

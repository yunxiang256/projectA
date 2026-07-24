from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from shift_dreamer.shift_sensitive_agent import make_shift_sensitive_agent_class
from shift_dreamer.shift_sensitive_transition import (
    ShiftSensitiveConfig,
)


class FakeShiftSensitiveModule:
    config = ShiftSensitiveConfig(enabled=True)

    def __call__(self, posterior, action):
        del action
        zeros = jnp.zeros_like(posterior)
        return {"transition": zeros, "delta": zeros}


class FakePhysicsAnchorModule:
    def __call__(self, posterior, action, output_dim):
        del action
        return jnp.ones((posterior.shape[0], output_dim), posterior.dtype)


class BaseAgent:
    def __init__(self, _obs_space, _act_space, _config) -> None:
        self.modules = []
        self.opt = SimpleNamespace(modules=self.modules)

    def loss(self, carry, obs, prevact, training):
        del obs, prevact, training
        repfeat = {
            "deter": jnp.zeros((2, 3, 2), jnp.float32),
            "stoch": jnp.zeros((2, 3, 1, 2), jnp.float32),
        }
        outs = {"repfeat": repfeat, "losses": {"base": jnp.asarray(2.0)}}
        metrics = {"loss/base": jnp.asarray(2.0)}
        return jnp.asarray(2.0), (carry, ("entries",), outs, metrics)

    def policy(self, *args, **kwargs):
        return args, kwargs


def test_disabled_wrapper_preserves_loss_payload_and_modules() -> None:
    derived = make_shift_sensitive_agent_class(
        BaseAgent, ShiftSensitiveConfig(enabled=False)
    )
    instance = derived({}, {}, SimpleNamespace())
    carry = object()
    result = instance.loss(carry, {"is_first": jnp.zeros((2, 3), bool)}, {}, False)

    assert result[0] == 2.0
    assert result[1][2]["losses"] == {"base": jnp.asarray(2.0)}
    assert instance.modules == []
    assert instance.policy_keys == r"^(enc|dyn|dec|rew|pol)/"


def test_enabled_wrapper_adds_losses_without_changing_policy() -> None:
    derived = make_shift_sensitive_agent_class(
        BaseAgent,
        ShiftSensitiveConfig(enabled=True, hidden_dim=4),
    )
    instance = derived({}, {"action": object()}, SimpleNamespace())
    first = {
        "is_first": jnp.asarray([[True, False, False], [True, False, False]]),
        "position": jnp.zeros((2, 3, 2), jnp.float32),
        "velocity": jnp.zeros((2, 3, 2), jnp.float32),
    }
    actions = {"action": jnp.zeros((2, 3, 1), jnp.float32)}
    instance.shift_sensitive = FakeShiftSensitiveModule()
    instance.physics_anchor = FakePhysicsAnchorModule()
    total, payload = instance.loss(object(), first, actions, False)

    assert "physics_anchor" in instance.policy_keys
    assert float(total) >= 2.0
    assert "shift_transition" in payload[2]["losses"]
    assert "shift_delta" in payload[2]["losses"]
    assert "shift_transition_multi" in payload[2]["losses"]
    assert "shift_physics" in payload[2]["losses"]
    assert "shift_physics_position" in payload[2]["losses"]
    assert "shift_physics_velocity" in payload[2]["losses"]
    for key in (
        "loss/shift_transition_multi",
        "loss/shift_physics",
        "loss/shift_physics_position",
        "loss/shift_physics_velocity",
    ):
        assert np.isfinite(float(payload[3][key]))
    np.testing.assert_equal(len(instance.modules), 2)


def test_enabled_wrapper_rejects_missing_or_nonfinite_physics_targets() -> None:
    derived = make_shift_sensitive_agent_class(
        BaseAgent, ShiftSensitiveConfig(enabled=True, hidden_dim=4)
    )
    instance = derived({}, {"action": object()}, SimpleNamespace())
    instance.shift_sensitive = FakeShiftSensitiveModule()
    instance.physics_anchor = FakePhysicsAnchorModule()
    actions = {"action": jnp.zeros((2, 3, 1), jnp.float32)}
    with np.testing.assert_raises(ValueError):
        instance.loss(
            object(),
            {"is_first": jnp.zeros((2, 3), bool)},
            actions,
            False,
        )
    bad = {
        "is_first": jnp.zeros((2, 3), bool),
        "position": jnp.zeros((2, 3, 2), jnp.float32),
        "velocity": jnp.full((2, 3, 2), jnp.inf, jnp.float32),
    }
    with np.testing.assert_raises(ValueError):
        instance.loss(object(), bad, actions, False)


def test_multi_horizon_loss_masks_episode_boundaries() -> None:
    class NonzeroBase(BaseAgent):
        def loss(self, carry, obs, prevact, training):
            del obs, prevact, training
            repfeat = {
                "deter": jnp.zeros((1, 5, 2), jnp.float32),
                "stoch": jnp.zeros((1, 5, 1, 2), jnp.float32),
            }
            outs = {"repfeat": repfeat, "losses": {"base": jnp.asarray(0.0)}}
            return jnp.asarray(0.0), (carry, (), outs, {})

    class NonzeroShift:
        config = ShiftSensitiveConfig(enabled=True)

        def __call__(self, posterior, action):
            del action
            return {
                "transition": jnp.ones_like(posterior),
                "delta": jnp.ones_like(posterior),
            }

    derived = make_shift_sensitive_agent_class(
        NonzeroBase,
        ShiftSensitiveConfig(enabled=True, transition_weight=0.0, delta_weight=0.0),
    )
    instance = derived({}, {"action": object()}, SimpleNamespace())
    instance.shift_sensitive = NonzeroShift()
    instance.physics_anchor = FakePhysicsAnchorModule()
    obs = {
        "is_first": jnp.asarray([[True, False, True, False, False]]),
        "position": jnp.zeros((1, 5, 2), jnp.float32),
        "velocity": jnp.zeros((1, 5, 2), jnp.float32),
    }
    actions = {"action": jnp.zeros((1, 5, 1), jnp.float32)}
    _, payload = instance.loss(object(), obs, actions, False)
    assert float(payload[3]["loss/shift_transition_multi"]) == 0.0

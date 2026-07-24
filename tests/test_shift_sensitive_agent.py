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


def test_enabled_wrapper_adds_losses_without_changing_policy() -> None:
    derived = make_shift_sensitive_agent_class(
        BaseAgent,
        ShiftSensitiveConfig(enabled=True, hidden_dim=4),
    )
    instance = derived({}, {"action": object()}, SimpleNamespace())
    first = {
        "is_first": jnp.asarray([[True, False, False], [True, False, False]])
    }
    actions = {"action": jnp.zeros((2, 3, 1), jnp.float32)}
    instance.shift_sensitive = FakeShiftSensitiveModule()
    total, payload = instance.loss(object(), first, actions, False)

    assert float(total) >= 2.0
    assert "shift_transition" in payload[2]["losses"]
    assert "shift_delta" in payload[2]["losses"]
    np.testing.assert_equal(len(instance.modules), 1)

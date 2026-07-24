"""Optional Shift-Sensitive DreamerV3 Agent loss wrapper."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import jax.numpy as jnp

from shift_dreamer.shift_sensitive_transition import (
    ShiftSensitiveConfig,
    ShiftSensitiveTransition,
    auxiliary_losses,
    transition_feature,
)


def _flatten_actions(actions: Mapping[str, Any]) -> Any:
    parts = [
        jnp.asarray(actions[key])
        for key in sorted(actions)
        if key != "reset"
    ]
    if not parts:
        raise ValueError("action mapping is empty")
    return jnp.concatenate(
        [part.reshape((*part.shape[:2], -1)) for part in parts], axis=-1
    )


def make_shift_sensitive_agent_class(
    base_agent: type[Any], config: ShiftSensitiveConfig
) -> type[Any]:
    """Create a base Agent subclass with an optional train-only auxiliary loss."""

    class ShiftSensitiveAgent(base_agent):
        def __init__(self, obs_space: Any, act_space: Any, agent_config: Any):
            super().__init__(obs_space, act_space, agent_config)
            if config.enabled:
                self.shift_sensitive = cast(
                    Any, ShiftSensitiveTransition
                )(config, name="shift_sensitive")
                self.modules = [*self.modules, self.shift_sensitive]
                self.opt.modules = self.modules

        def loss(
            self,
            carry: Any,
            obs: Mapping[str, Any],
            prevact: Mapping[str, Any],
            training: Any,
        ) -> Any:
            base_loss, payload = super().loss(carry, obs, prevact, training)
            if not config.enabled:
                return base_loss, payload
            new_carry, entries, outs, metrics = payload
            if "repfeat" not in outs:
                raise ValueError("upstream loss must expose repfeat")
            features = transition_feature(outs["repfeat"])
            if features.ndim != 3 or features.shape[1] < 2:
                raise ValueError("repfeat must contain at least two time steps")
            actions = _flatten_actions(prevact)
            if actions.shape[:2] != features.shape[:2]:
                raise ValueError("action and repfeat time shapes must match")
            posterior = features[:, :-1].reshape((-1, features.shape[-1]))
            posterior_next = features[:, 1:].reshape((-1, features.shape[-1]))
            action = actions[:, 1:].reshape((-1, actions.shape[-1]))
            mask = (~jnp.asarray(obs["is_first"][:, 1:])).reshape((-1,))
            losses = auxiliary_losses(
                self.shift_sensitive,
                posterior,
                action,
                posterior_next,
                posterior_next,
                mask,
            )
            transition_loss = losses["transition"]
            delta_loss = losses["delta"]
            total = (
                base_loss
                + config.transition_weight * transition_loss
                + config.delta_weight * delta_loss
            )
            metrics = dict(metrics)
            metrics["loss/shift_transition"] = transition_loss
            metrics["loss/shift_delta"] = delta_loss
            outs = dict(outs)
            loss_outputs = dict(outs.get("losses", {}))
            loss_outputs.update(
                {
                    "shift_transition": transition_loss,
                    "shift_delta": delta_loss,
                }
            )
            outs["losses"] = loss_outputs
            return total, (new_carry, entries, outs, metrics)

    ShiftSensitiveAgent.__name__ = f"ShiftSensitive{base_agent.__name__}"
    return ShiftSensitiveAgent

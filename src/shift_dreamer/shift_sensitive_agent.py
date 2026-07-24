"""Optional Shift-Sensitive DreamerV3 Agent loss wrapper."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import jax
import jax.numpy as jnp

from shift_dreamer.shift_sensitive_transition import (
    PhysicsAnchor,
    ShiftSensitiveConfig,
    ShiftSensitiveTransition,
    auxiliary_losses,
    masked_huber_mean,
    physics_anchor_loss,
    physics_anchor_targets,
    transition_feature,
    unroll_transition,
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
        @property
        def policy_keys(self) -> str:
            if not config.enabled:
                try:
                    return super().policy_keys
                except AttributeError:
                    return r"^(enc|dyn|dec|rew|pol)/"
            return r"^(enc|dyn|dec|rew|pol|physics_anchor)/"

        def __init__(self, obs_space: Any, act_space: Any, agent_config: Any):
            super().__init__(obs_space, act_space, agent_config)
            if config.enabled:
                self.shift_sensitive = cast(
                    Any, ShiftSensitiveTransition
                )(config, name="shift_sensitive")
                self.physics_anchor = cast(Any, PhysicsAnchor)(
                    config, name="physics_anchor"
                )
                self.modules = [
                    *self.modules,
                    self.shift_sensitive,
                    self.physics_anchor,
                ]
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
            target_features = jax.lax.stop_gradient(features)
            multi_step_loss = jnp.asarray(0.0, dtype=features.dtype)
            multi_count = 0
            for horizon in config.horizons:
                if horizon == 1:
                    continue
                starts = features.shape[1] - horizon
                if starts <= 0:
                    continue
                initial = features[:, :starts].reshape((-1, features.shape[-1]))
                action_windows = jnp.stack(
                    [
                        actions[:, 1 + offset : 1 + offset + starts]
                        for offset in range(horizon)
                    ],
                    axis=2,
                )
                action_windows = action_windows.reshape(
                    (-1, horizon, actions.shape[-1])
                )
                predictions = unroll_transition(
                    self.shift_sensitive, initial, action_windows, (horizon,)
                )
                target = target_features[:, horizon : horizon + starts].reshape(
                    (-1, features.shape[-1])
                )
                boundary = jnp.stack(
                    [
                        jnp.asarray(
                            obs["is_first"][:, 1 + offset : 1 + offset + starts]
                        )
                        for offset in range(horizon)
                    ],
                    axis=2,
                )
                horizon_mask = (~jnp.any(boundary, axis=2)).reshape((-1,))
                # Use the recursively predicted terminal state for h>1.
                prediction = predictions[horizon]
                terminal_loss = masked_huber_mean(
                    prediction, target, horizon_mask
                )
                multi_step_loss = multi_step_loss + terminal_loss
                multi_count += 1
            if multi_count:
                multi_step_loss = multi_step_loss / multi_count

            anchor_targets = physics_anchor_targets(obs)
            if anchor_targets.shape[:2] != features.shape[:2]:
                raise ValueError("physics target and repfeat time shapes must match")
            position_shape = jnp.asarray(obs["position"]).shape[2:]
            position_dim = 1
            for size in position_shape:
                position_dim *= int(size)
            anchor_target = anchor_targets[:, 1:].reshape(
                (-1, anchor_targets.shape[-1])
            )
            physics_total, physics_position, physics_velocity = physics_anchor_loss(
                self.physics_anchor,
                posterior,
                action,
                anchor_target,
                mask,
                config.normalization_epsilon,
                position_dim,
            )
            total = (
                base_loss
                + config.transition_weight * transition_loss
                + config.delta_weight * delta_loss
                + config.multi_step_weight * multi_step_loss
                + config.physics_weight * physics_total
            )
            metrics = dict(metrics)
            metrics["loss/shift_transition"] = transition_loss
            metrics["loss/shift_delta"] = delta_loss
            metrics["loss/shift_transition_multi"] = multi_step_loss
            metrics["loss/shift_physics"] = physics_total
            metrics["loss/shift_physics_position"] = physics_position
            metrics["loss/shift_physics_velocity"] = physics_velocity
            outs = dict(outs)
            loss_outputs = dict(outs.get("losses", {}))
            loss_outputs.update(
                {
                    "shift_transition": transition_loss,
                    "shift_delta": delta_loss,
                    "shift_transition_multi": multi_step_loss,
                    "shift_physics": physics_total,
                    "shift_physics_position": physics_position,
                    "shift_physics_velocity": physics_velocity,
                }
            )
            outs["losses"] = loss_outputs
            return total, (new_carry, entries, outs, metrics)

    ShiftSensitiveAgent.__name__ = f"ShiftSensitive{base_agent.__name__}"
    return ShiftSensitiveAgent

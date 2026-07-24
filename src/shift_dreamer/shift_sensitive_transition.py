"""Optional action-conditioned shift-sensitive latent transition losses."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import ninjax as nj
from jax import core as jax_core


@dataclass(frozen=True)
class ShiftSensitiveConfig:
    """Configuration for the train-only latent transition auxiliary objective."""

    enabled: bool = False
    transition_weight: float = 0.1
    delta_weight: float = 0.05
    hidden_dim: int = 128
    rank: int = 0
    physics_weight: float = 0.2
    multi_step_weight: float = 0.1
    horizons: tuple[int, ...] = (1, 3)
    normalization_epsilon: float = 1e-3

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        for name, value in (
            ("transition_weight", self.transition_weight),
            ("delta_weight", self.delta_weight),
            ("physics_weight", self.physics_weight),
            ("multi_step_weight", self.multi_step_weight),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{name} must be non-negative and finite")
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim <= 0
        ):
            raise ValueError("hidden_dim must be positive")
        if (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 0
        ):
            raise ValueError("rank must be non-negative")
        if (
            isinstance(self.normalization_epsilon, bool)
            or not isinstance(self.normalization_epsilon, int | float)
            or not math.isfinite(float(self.normalization_epsilon))
            or self.normalization_epsilon <= 0
        ):
            raise ValueError("normalization_epsilon must be positive and finite")
        horizons = tuple(self.horizons)
        if (
            not horizons
            or any(type(value) is not int or value <= 0 for value in horizons)
            or tuple(sorted(set(horizons))) != horizons
            or 1 not in horizons
        ):
            raise ValueError(
                "horizons must be strictly increasing positive integers containing one"
            )
        object.__setattr__(self, "horizons", horizons)


def transition_feature(feat: Mapping[str, Any]) -> jax.Array:
    """Flatten an RSSM feature into a deterministic batch-by-vector tensor."""
    if "deter" not in feat or "stoch" not in feat:
        raise ValueError("feature must contain deter and stoch")
    deter = jnp.asarray(feat["deter"])
    stoch = jnp.asarray(feat["stoch"])
    if deter.ndim < 2 or stoch.ndim < 3:
        raise ValueError("feature tensors must include a batch dimension")
    if deter.shape[0] != stoch.shape[0]:
        raise ValueError("feature batch shapes must match")
    stoch = stoch.reshape((*stoch.shape[:-2], -1))
    if deter.shape[:-1] != stoch.shape[:-1]:
        raise ValueError("feature shapes must match")
    return jnp.concatenate((deter, stoch), axis=-1)


def action_conditioned_targets(
    posterior: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return detached position-like and velocity-like halves of a feature."""
    posterior = jnp.asarray(posterior)
    if posterior.ndim != 2:
        raise ValueError("posterior must be a batch-by-vector tensor")
    if posterior.shape[-1] % 2:
        raise ValueError("posterior feature dimension must be even")
    midpoint = posterior.shape[-1] // 2
    detached = jax.lax.stop_gradient(posterior)
    return detached[:, :midpoint], detached[:, midpoint:]


def huber_loss(
    prediction: jax.Array, target: jax.Array, delta: float = 1.0
) -> jax.Array:
    """Return elementwise Huber loss with a positive transition point."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    error = jnp.asarray(prediction) - jnp.asarray(target)
    absolute = jnp.abs(error)
    quadratic = 0.5 * jnp.square(error)
    linear = delta * (absolute - 0.5 * delta)
    return jnp.where(absolute <= delta, quadratic, linear)


class ShiftSensitiveTransition(nj.Module):
    """Small NinJax predictor for action-conditioned latent transitions."""

    def __init__(self, config: ShiftSensitiveConfig) -> None:
        self.config = config

    def _linear(self, inputs: jax.Array, name: str, output_dim: int) -> jax.Array:
        input_dim = int(inputs.shape[-1])
        scale = 1.0 / max(1.0, input_dim**0.5)
        seed = cast(jax.Array, nj.seed())
        if self.config.rank > 0 and name == "output":
            rank = min(self.config.rank, input_dim, output_dim)
            down = self.value(
                f"{name}/down",
                lambda: jax.random.normal(
                    seed, (input_dim, rank), dtype=inputs.dtype
                )
                * scale,
            )
            up = self.value(
                f"{name}/up", jnp.zeros, (rank, output_dim), inputs.dtype
            )
            projected = (inputs @ down) @ up
        else:
            kernel = self.value(
                f"{name}/kernel",
                lambda: jax.random.normal(
                    seed, (input_dim, output_dim), dtype=inputs.dtype
                )
                * scale,
            )
            projected = inputs @ kernel
        bias = self.value(
            f"{name}/bias", jnp.zeros, (output_dim,), inputs.dtype
        )
        return projected + bias

    def __call__(
        self, posterior: jax.Array, action: jax.Array
    ) -> dict[str, jax.Array]:
        posterior = jnp.asarray(posterior)
        action = jnp.asarray(action, dtype=posterior.dtype)
        if posterior.ndim != 2 or action.ndim != 2:
            raise ValueError("posterior and action must be batch-by-vector tensors")
        if posterior.shape[0] != action.shape[0]:
            raise ValueError("posterior and action batch shapes must match")
        inputs = jnp.concatenate((posterior, action), axis=-1)
        hidden = jax.nn.silu(self._linear(inputs, "hidden", self.config.hidden_dim))
        output = self._linear(hidden, "output", posterior.shape[-1])
        return {"transition": output, "delta": output}


class PhysicsAnchor(nj.Module):
    """Train-only predictor for public position and velocity targets."""

    def __init__(self, config: ShiftSensitiveConfig) -> None:
        self.config = config

    def _linear(self, inputs: jax.Array, name: str, output_dim: int) -> jax.Array:
        input_dim = int(inputs.shape[-1])
        scale = 1.0 / max(1.0, input_dim**0.5)
        seed = cast(jax.Array, nj.seed())
        kernel = self.value(
            f"{name}/kernel",
            lambda: jax.random.normal(seed, (input_dim, output_dim), inputs.dtype)
            * scale,
        )
        bias = self.value(
            f"{name}/bias", jnp.zeros, (output_dim,), inputs.dtype
        )
        return inputs @ kernel + bias

    def __call__(
        self,
        posterior: jax.Array,
        action: jax.Array,
        output_dim: int,
    ) -> jax.Array:
        posterior = jnp.asarray(posterior)
        action = jnp.asarray(action, dtype=posterior.dtype)
        if posterior.ndim != 2 or action.ndim != 2:
            raise ValueError("posterior and action must be batch-by-vector tensors")
        if posterior.shape[0] != action.shape[0]:
            raise ValueError("posterior and action batch shapes must match")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        inputs = jnp.concatenate((posterior, action), axis=-1)
        hidden = jax.nn.silu(
            self._linear(inputs, "hidden", self.config.hidden_dim)
        )
        return self._linear(hidden, "output", output_dim)


def _masked_mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    mask = jnp.asarray(mask, dtype=values.dtype)
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must match the batch dimension")
    weights = mask.reshape((-1,) + (1,) * (values.ndim - 1))
    denominator = jnp.maximum(jnp.sum(mask), 1.0) * values.shape[-1]
    return jnp.sum(values * weights) / denominator



def robust_scale(values: jax.Array, epsilon: float) -> jax.Array:
    """Return a stop-gradient per-dimension median/MAD scale."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    values = jnp.asarray(values)
    if values.ndim < 1 or values.shape[0] == 0:
        raise ValueError("values must contain a non-empty batch dimension")
    center = jnp.median(values, axis=0)
    deviation = jnp.median(jnp.abs(values - center), axis=0)
    scale = jnp.maximum(1.4826 * deviation, epsilon)
    return jax.lax.stop_gradient(scale)


def masked_huber_mean(
    prediction: jax.Array,
    target: jax.Array,
    mask: jax.Array,
    scale: jax.Array | None = None,
) -> jax.Array:
    """Return a finite masked Huber mean with optional detached scaling."""
    prediction = jnp.asarray(prediction)
    target = jnp.asarray(target)
    if prediction.shape != target.shape or prediction.ndim < 2:
        raise ValueError("prediction and target shapes must match")
    mask = jnp.asarray(mask, dtype=prediction.dtype)
    if mask.ndim != 1 or mask.shape[0] != prediction.shape[0]:
        raise ValueError("mask must match the batch dimension")
    if scale is None:
        scale = jnp.ones((prediction.shape[-1],), prediction.dtype)
    else:
        scale = jnp.asarray(scale, dtype=prediction.dtype)
        if scale.shape == (prediction.shape[-1],):
            scale = scale.reshape(
                (1,) * (prediction.ndim - 2) + (prediction.shape[-1],)
            )
        elif scale.shape != prediction.shape[1:]:
            raise ValueError("scale must match the trailing feature dimensions")
        if not isinstance(scale, jax_core.Tracer) and (
            not bool(jnp.all(jnp.isfinite(scale))) or bool(jnp.any(scale <= 0))
        ):
            raise ValueError("scale must be finite and positive")
    normalized = (prediction - target) / jax.lax.stop_gradient(scale)
    values = huber_loss(normalized, jnp.zeros_like(normalized))
    weights = mask.reshape((-1,) + (1,) * (values.ndim - 1))
    feature_volume = math.prod(values.shape[1:])
    denominator = jnp.maximum(jnp.sum(mask), 1.0) * feature_volume
    result = jnp.sum(values * weights) / denominator
    return jnp.where(jnp.sum(mask) > 0, result, jnp.asarray(0.0, prediction.dtype))


def unroll_transition(
    module: Any,
    posterior: jax.Array,
    actions: jax.Array,
    horizons: tuple[int, ...],
) -> dict[int, jax.Array]:
    """Recursively predict configured transition horizons."""
    posterior = jnp.asarray(posterior)
    actions = jnp.asarray(actions, dtype=posterior.dtype)
    if posterior.ndim != 2 or actions.ndim != 3:
        raise ValueError("posterior and actions must have batch tensors")
    if posterior.shape[0] != actions.shape[0]:
        raise ValueError("posterior and actions batch shapes must match")
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("horizons must be positive")
    maximum = max(horizons)
    if actions.shape[1] < maximum:
        raise ValueError("actions do not cover requested horizons")
    current = posterior
    predictions: dict[int, jax.Array] = {}
    for step in range(1, maximum + 1):
        output = module(current, actions[:, step - 1])
        if not isinstance(output, Mapping) or "transition" not in output:
            raise ValueError("transition module output is invalid")
        current = jnp.asarray(output["transition"])
        if current.shape != posterior.shape:
            raise ValueError("transition prediction shape mismatch")
        if step in horizons:
            predictions[step] = current
    return predictions


def physics_anchor_targets(obs: Mapping[str, Any]) -> jax.Array:
    """Flatten public position/velocity observations into aligned targets."""
    if "position" not in obs or "velocity" not in obs:
        raise ValueError("position and velocity targets are required")
    position = jnp.asarray(obs["position"])
    velocity = jnp.asarray(obs["velocity"])
    if position.ndim < 2 or velocity.ndim < 2:
        raise ValueError("position and velocity targets need batch and time")
    if position.ndim == 2 and velocity.ndim == 2:
        if position.shape[0] != velocity.shape[0]:
            raise ValueError("position and velocity target batches must match")
        if not isinstance(position, jax_core.Tracer) and (
            not bool(jnp.all(jnp.isfinite(position)))
            or not bool(jnp.all(jnp.isfinite(velocity)))
        ):
            raise ValueError("physics targets must be finite")
        return jnp.concatenate((position, velocity), axis=-1)
    if position.shape[:2] != velocity.shape[:2]:
        raise ValueError("position and velocity target shapes must match")
    if not isinstance(position, jax_core.Tracer) and (
        not bool(jnp.all(jnp.isfinite(position)))
        or not bool(jnp.all(jnp.isfinite(velocity)))
    ):
        raise ValueError("physics targets must be finite")
    position = position.reshape((*position.shape[:2], -1))
    velocity = velocity.reshape((*velocity.shape[:2], -1))
    return jnp.concatenate((position, velocity), axis=-1)


def physics_anchor_loss(
    module: Any,
    posterior: jax.Array,
    action: jax.Array,
    target: jax.Array,
    mask: jax.Array,
    epsilon: float,
    position_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return total, position, and velocity masked normalized Huber losses."""
    posterior = jnp.asarray(posterior)
    action = jnp.asarray(action)
    target = jnp.asarray(target)
    if target.ndim != 2 or target.shape[0] != posterior.shape[0]:
        raise ValueError("physics target batch shape must match posterior")
    if position_dim <= 0 or position_dim >= target.shape[-1]:
        raise ValueError("position_dim must split position and velocity targets")
    prediction = jnp.asarray(module(posterior, action, int(target.shape[-1])))
    if prediction.shape != target.shape:
        raise ValueError("physics anchor prediction shape mismatch")
    position_target = target[:, :position_dim]
    velocity_target = target[:, position_dim:]
    position_scale = robust_scale(position_target, epsilon)
    velocity_scale = robust_scale(velocity_target, epsilon)
    position_loss = masked_huber_mean(
        prediction[:, :position_dim], position_target, mask, position_scale
    )
    velocity_loss = masked_huber_mean(
        prediction[:, position_dim:], velocity_target, mask, velocity_scale
    )
    return position_loss + velocity_loss, position_loss, velocity_loss


def auxiliary_losses(
    module: Any,
    posterior: jax.Array,
    action: jax.Array,
    prior_next: jax.Array,
    posterior_next: jax.Array,
    mask: jax.Array,
) -> dict[str, jax.Array]:
    """Compute masked transition and deterministic-delta auxiliary losses."""
    del prior_next
    posterior = jnp.asarray(posterior)
    posterior_next = jax.lax.stop_gradient(jnp.asarray(posterior_next))
    if posterior.ndim != 2 or posterior_next.shape != posterior.shape:
        raise ValueError("posterior transition shapes must match")
    if not getattr(module.config, "enabled", False):
        zero = jnp.asarray(0.0, dtype=posterior.dtype)
        return {"transition": zero, "delta": zero}
    predictions = module(posterior, action)
    transition_target = posterior_next
    delta_target = jax.lax.stop_gradient(posterior_next - posterior)
    return {
        "transition": _masked_mean(
            huber_loss(predictions["transition"], transition_target), mask
        ),
        "delta": _masked_mean(
            huber_loss(predictions["delta"], delta_target), mask
        ),
    }

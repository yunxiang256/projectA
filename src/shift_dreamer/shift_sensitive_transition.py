"""Optional action-conditioned shift-sensitive latent transition losses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import ninjax as nj


@dataclass(frozen=True)
class ShiftSensitiveConfig:
    """Configuration for the train-only latent transition auxiliary objective."""

    enabled: bool = False
    transition_weight: float = 0.1
    delta_weight: float = 0.05
    hidden_dim: int = 128
    rank: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        if self.transition_weight < 0:
            raise ValueError("transition_weight must be non-negative")
        if self.delta_weight < 0:
            raise ValueError("delta_weight must be non-negative")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.rank < 0:
            raise ValueError("rank must be non-negative")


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


def _masked_mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    mask = jnp.asarray(mask, dtype=values.dtype)
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must match the batch dimension")
    weights = mask.reshape((-1,) + (1,) * (values.ndim - 1))
    denominator = jnp.maximum(jnp.sum(mask), 1.0) * values.shape[-1]
    return jnp.sum(values * weights) / denominator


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

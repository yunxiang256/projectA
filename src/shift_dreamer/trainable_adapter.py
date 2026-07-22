"""NinJAX-owned static low-rank adapter parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import ninjax as nj


@dataclass(frozen=True)
class TrainableAdapterConfig:
    capacity: int = 8
    feature_dim: int = 4096
    rank: int = 8
    init_scale: float = 0.01

    def __post_init__(self) -> None:
        if self.capacity < 2:
            raise ValueError("capacity must be at least two")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.init_scale <= 0:
            raise ValueError("init_scale must be positive")


class TrainableLowRankBank(nj.Module):
    """Apply a dense route over a fixed-capacity low-rank residual bank."""

    def __init__(self, config: TrainableAdapterConfig) -> None:
        self.config = config

    def __call__(
        self,
        features: Any,
        route: Any,
        enabled: Any,
    ) -> Any:
        features = jnp.asarray(features)
        route = jnp.asarray(route, dtype=features.dtype)
        if features.shape[-1] != self.config.feature_dim:
            raise ValueError("feature shape does not match adapter feature_dim")
        if (
            route.shape[-1] != self.config.capacity
            or route.shape[:-1] != features.shape[:-1]
        ):
            raise ValueError("route shape must match feature batch and capacity")
        shape_down = (
            self.config.capacity,
            self.config.feature_dim,
            self.config.rank,
        )
        shape_up = (
            self.config.capacity,
            self.config.rank,
            self.config.feature_dim,
        )
        def initialize_down() -> Any:
            seed = cast(jax.Array, nj.seed())
            return (
                jax.random.normal(seed, shape_down, features.dtype)
                * self.config.init_scale
            )

        down = self.value("down", initialize_down)
        up = self.value("up", jnp.zeros, shape_up, features.dtype)
        residual = jnp.einsum(
            "...i,kir,kro,...k->...o", features, down, up, route
        )
        gate = jnp.asarray(enabled, dtype=features.dtype)
        if gate.shape:
            raise ValueError("enabled gate must be scalar")
        return features + gate * residual

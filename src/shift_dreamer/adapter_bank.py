"""Static sparse low-rank adapter bank primitives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

STATE_VERSION = 1


@dataclass(frozen=True)
class AdapterBankConfig:
    capacity: int = 8
    feature_dim: int = 8
    rank: int = 8
    top_k: int = 2

    def __post_init__(self) -> None:
        if self.capacity < 2:
            raise ValueError("capacity must be at least two")
        if self.feature_dim <= 0 or self.rank <= 0:
            raise ValueError("feature_dim and rank must be positive")
        if not 1 <= self.top_k <= self.capacity:
            raise ValueError("top_k must be between one and capacity")


def compose_low_rank(
    features: Any,
    down: Any,
    up: Any,
    weights: Any,
) -> Any:
    """Compose same-dimensional low-rank residuals with sparse weights."""
    features = jnp.asarray(features)
    down = jnp.asarray(down)
    up = jnp.asarray(up)
    weights = jnp.asarray(weights)
    residual = jnp.einsum("bi,kir,kro,bk->bo", features, down, up, weights)
    return features + residual


class AdapterBank:
    """Host-owned static-capacity adapter parameter bank."""

    def __init__(self, config: AdapterBankConfig | None = None) -> None:
        self.config = config or AdapterBankConfig()
        self.down = np.zeros(
            (self.config.capacity, self.config.feature_dim, self.config.rank),
            np.float32,
        )
        self.up = np.zeros(
            (self.config.capacity, self.config.rank, self.config.feature_dim),
            np.float32,
        )
        self.active = np.zeros(self.config.capacity, bool)
        self.use_count = np.zeros(self.config.capacity, np.int64)
        self.last_used = np.full(self.config.capacity, -1, np.int64)

    def acquire(self, step: int) -> dict[str, object]:
        self._validate_step(step)
        free = np.flatnonzero(~self.active)
        if len(free):
            adapter_id = int(free[0])
            self.active[adapter_id] = True
            self.last_used[adapter_id] = step
            return {
                "event": "allocate",
                "adapter_id": adapter_id,
                "reason": "free_slot",
            }
        return self._merge(step)

    def reuse(self, adapter_id: int, step: int) -> dict[str, object]:
        self._validate_step(step)
        self._validate_id(adapter_id)
        if not self.active[adapter_id]:
            raise ValueError("cannot reuse inactive adapter")
        self.use_count[adapter_id] += 1
        self.last_used[adapter_id] = step
        return {"event": "reuse", "adapter_id": adapter_id, "reason": "retrieved"}

    def state_dict(self) -> dict[str, object]:
        return {
            "version": STATE_VERSION,
            "config": asdict(self.config),
            "down": self.down.tolist(),
            "up": self.up.tolist(),
            "active": self.active.tolist(),
            "use_count": self.use_count.tolist(),
            "last_used": self.last_used.tolist(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {
            "version", "config", "down", "up", "active", "use_count", "last_used"
        }
        if set(state) != expected:
            raise ValueError("adapter bank state schema")
        if state["version"] != STATE_VERSION:
            raise ValueError("adapter bank state version")
        raw_config = state["config"]
        if not isinstance(raw_config, Mapping):
            raise ValueError("adapter bank state config")
        config = AdapterBankConfig(**dict(raw_config))
        if config != self.config:
            raise ValueError("adapter bank state config")
        down = np.asarray(state["down"], np.float32)
        up = np.asarray(state["up"], np.float32)
        active = np.asarray(state["active"], bool)
        use_count = np.asarray(state["use_count"], np.int64)
        last_used = np.asarray(state["last_used"], np.int64)
        if (
            down.shape != self.down.shape
            or up.shape != self.up.shape
            or active.shape != self.active.shape
            or use_count.shape != self.use_count.shape
            or last_used.shape != self.last_used.shape
            or not np.isfinite(down).all()
            or not np.isfinite(up).all()
            or (use_count < 0).any()
        ):
            raise ValueError("adapter bank state arrays")
        self.down = down
        self.up = up
        self.active = active
        self.use_count = use_count
        self.last_used = last_used

    def _merge(self, step: int) -> dict[str, object]:
        active_ids = np.flatnonzero(self.active)
        if len(active_ids) < 2:
            raise RuntimeError("adapter capacity merge requires two active slots")
        ordered = sorted(
            (int(adapter_id) for adapter_id in active_ids),
            key=lambda adapter_id: (
                int(self.last_used[adapter_id]),
                int(self.use_count[adapter_id]),
                adapter_id,
            ),
        )
        target, source = ordered[:2]
        self.down[target] = (self.down[target] + self.down[source]) / 2
        self.up[target] = (self.up[target] + self.up[source]) / 2
        self.use_count[target] += self.use_count[source]
        self.last_used[target] = step
        self.active[source] = False
        self.use_count[source] = 0
        self.last_used[source] = -1
        return {
            "event": "merge",
            "target": target,
            "source": source,
            "reason": "capacity_exhausted",
        }

    def _validate_id(self, adapter_id: int) -> None:
        if isinstance(adapter_id, bool) or not 0 <= adapter_id < self.config.capacity:
            raise ValueError("adapter id is out of range")

    @staticmethod
    def _validate_step(step: int) -> None:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("adapter step must be non-negative")

"""Regime- and boundary-safe facade over the upstream replay buffer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

STATE_VERSION = 1


class ReplayBoundaryError(RuntimeError):
    """Raised when no sampled sequence satisfies regime-safe invariants."""


class BoundaryAwareReplay:
    def __init__(self, replay: Any, max_attempts: int = 32) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        self._replay = replay
        self.max_attempts = max_attempts
        self.rejected_samples = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._replay, name)

    def add(self, step: Mapping[str, Any], worker: int = 0) -> Any:
        self._reject_oracle_keys(step)
        return self._replay.add(step, worker)

    def sample(self, batch: int, mode: str = "train") -> Any:
        for _ in range(self.max_attempts):
            data = self._replay.sample(batch, mode)
            self._reject_oracle_keys(data)
            if self._is_safe_sequence(data):
                return data
            self.rejected_samples += 1
        raise ReplayBoundaryError(
            "no valid regime-safe sequence within max_attempts"
        )

    def update(self, data: Mapping[str, Any]) -> Any:
        self._reject_oracle_keys(data)
        return self._replay.update(data)

    def stats(self) -> dict[str, Any]:
        stats = dict(self._replay.stats())
        stats["rejected_samples"] = self.rejected_samples
        return stats

    def save(self) -> dict[str, object]:
        return {
            "version": STATE_VERSION,
            "replay": self._replay.save(),
            "rejected_samples": self.rejected_samples,
        }

    def load(self, data: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        if data is None:
            return self._replay.load(**kwargs)
        if set(data) == {"version", "replay", "rejected_samples"}:
            if data["version"] != STATE_VERSION:
                raise ValueError("replay state version")
            rejected = data["rejected_samples"]
            if (
                isinstance(rejected, bool)
                or not isinstance(rejected, int)
                or rejected < 0
            ):
                raise ValueError("replay rejected_samples state")
            self.rejected_samples = rejected
            return self._replay.load(data["replay"], **kwargs)
        return self._replay.load(data, **kwargs)

    @staticmethod
    def _reject_oracle_keys(data: Mapping[str, Any]) -> None:
        if any(
            any(
                term in key.lower()
                for term in ("oracle", "factor", "scale", "schedule")
            )
            for key in data
        ):
            raise ValueError("oracle metadata is forbidden in replay")

    @staticmethod
    def _is_safe_sequence(data: Mapping[str, Any]) -> bool:
        if "detector/boundary" not in data or "detector/regime" not in data:
            raise ValueError("detector replay fields are required")
        boundaries = np.asarray(data["detector/boundary"], bool)
        regimes = np.asarray(data["detector/regime"], np.int32)
        if boundaries.ndim != 2 or regimes.shape != boundaries.shape:
            raise ValueError("detector replay fields must have [B, T] shape")
        if np.any(boundaries[:, 1:]):
            return False
        return bool(np.all(regimes == regimes[:, :1]))

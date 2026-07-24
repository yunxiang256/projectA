"""Regime- and boundary-safe facade over the upstream replay buffer."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

STATE_VERSION = 2
REJECTION_REASONS = ("cross_boundary", "mixed_regime")


class ReplayBoundaryError(RuntimeError):
    """Raised when no sampled sequence satisfies regime-safe invariants."""


class BoundaryAwareReplay:
    def __init__(
        self,
        replay: Any,
        max_attempts: int = 32,
        artifact_path: Path | None = None,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        self._replay = replay
        self.max_attempts = max_attempts
        self.accepted_samples = 0
        self.rejected_samples = 0
        self.rejection_reasons = {reason: 0 for reason in REJECTION_REASONS}
        self.artifact_path = (
            Path(artifact_path) if artifact_path is not None else None
        )
        self._write_artifact()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._replay, name)

    def __len__(self) -> int:
        return len(self._replay)

    def add(self, step: Mapping[str, Any], worker: int = 0) -> Any:
        self._reject_oracle_keys(step)
        return self._replay.add(step, worker)

    def sample(self, batch: int, mode: str = "train") -> Any:
        for _ in range(self.max_attempts):
            data = self._replay.sample(batch, mode)
            self._reject_oracle_keys(data)
            failures = self._validation_failures(data)
            if not failures:
                self.accepted_samples += 1
                self._write_artifact()
                return data
            self.rejected_samples += 1
            for reason in failures:
                self.rejection_reasons[reason] += 1
            self._write_artifact()
        raise ReplayBoundaryError(
            "no valid regime-safe sequence within max_attempts"
        )

    def update(self, data: Mapping[str, Any]) -> Any:
        self._reject_oracle_keys(data)
        return self._replay.update(data)

    def stats(self) -> dict[str, Any]:
        self._write_artifact()
        stats = dict(self._replay.stats())
        stats["accepted_samples"] = self.accepted_samples
        stats["rejected_samples"] = self.rejected_samples
        for reason, count in self.rejection_reasons.items():
            stats[f"rejected_{reason}"] = count
        return stats

    def save(self) -> dict[str, object]:
        self._write_artifact()
        return {
            "version": STATE_VERSION,
            "replay": self._replay.save(),
            "accepted_samples": self.accepted_samples,
            "rejected_samples": self.rejected_samples,
            "rejection_reasons": dict(self.rejection_reasons),
        }

    def load(self, data: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        if data is None:
            return self._replay.load(**kwargs)
        expected = {
            "version", "replay", "accepted_samples", "rejected_samples",
            "rejection_reasons",
        }
        if set(data) == expected:
            if data["version"] != STATE_VERSION:
                raise ValueError("replay state version")
            accepted = data["accepted_samples"]
            rejected = data["rejected_samples"]
            reasons = data["rejection_reasons"]
            if (
                type(accepted) is not int
                or accepted < 0
                or type(rejected) is not int
                or rejected < 0
                or not isinstance(reasons, Mapping)
                or set(reasons) != set(REJECTION_REASONS)
                or any(
                    type(value) is not int or value < 0
                    for value in reasons.values()
                )
                or any(value > rejected for value in reasons.values())
            ):
                raise ValueError("replay sample audit state")
            result = self._replay.load(data["replay"], **kwargs)
            self.accepted_samples = accepted
            self.rejected_samples = rejected
            self.rejection_reasons = dict(reasons)
            self._write_artifact()
            return result
        return self._replay.load(data, **kwargs)

    def _write_artifact(self) -> None:
        if self.artifact_path is None:
            return
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": STATE_VERSION,
            "max_attempts": self.max_attempts,
            "accepted_samples": self.accepted_samples,
            "rejected_samples": self.rejected_samples,
            "rejection_reasons": dict(self.rejection_reasons),
        }
        temporary = self.artifact_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.artifact_path)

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
    def _validation_failures(data: Mapping[str, Any]) -> tuple[str, ...]:
        if "detector/boundary" not in data or "detector/regime" not in data:
            raise ValueError("detector replay fields are required")
        boundaries = np.asarray(data["detector/boundary"], bool)
        regimes = np.asarray(data["detector/regime"], np.int32)
        if boundaries.ndim != 2 or regimes.shape != boundaries.shape:
            raise ValueError("detector replay fields must have [B, T] shape")
        failures = []
        if np.any(boundaries[:, 1:]):
            failures.append("cross_boundary")
        if not np.all(regimes == regimes[:, :1]):
            failures.append("mixed_regime")
        return tuple(failures)

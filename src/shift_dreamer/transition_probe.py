"""Deterministic action-conditioned transition probe for physical shifts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

RECORD_KEYS = frozenset({"step", "reset", "state", "action", "next_state"})
FORBIDDEN_TERMS = ("oracle", "factor", "scale", "regime", "schedule")


@dataclass(frozen=True)
class TransitionRecord:
    step: int
    state: tuple[float, ...]
    action: tuple[float, ...]
    next_state: tuple[float, ...]


@dataclass(frozen=True)
class TransitionProbeConfig:
    ridge: float = 1e-3
    scale_floor: float = 1e-4

    def __post_init__(self) -> None:
        if not math.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("ridge must be finite and non-negative")
        if not math.isfinite(self.scale_floor) or self.scale_floor <= 0:
            raise ValueError("scale_floor must be finite and positive")


def _vector(value: object, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    values = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in values):
        raise ValueError(f"{label} must contain finite values")
    return values


def _parse_record(value: object, previous_step: int | None) -> TransitionRecord:
    if not isinstance(value, dict) or set(value) != RECORD_KEYS:
        raise ValueError("transition record schema")
    encoded = json.dumps(value, sort_keys=True).lower()
    if any(term in encoded for term in FORBIDDEN_TERMS):
        raise ValueError("transition record contains forbidden metadata")
    step = value["step"]
    if type(step) is not int or step < 0:
        raise ValueError("transition step must be a non-negative integer")
    if previous_step is not None and step <= previous_step:
        raise ValueError("transition steps must be strictly monotonic")
    if value["reset"] is not False:
        raise ValueError("transition records must not be reset records")
    state = _vector(value["state"], "state")
    action = _vector(value["action"], "action")
    next_state = _vector(value["next_state"], "next_state")
    if len(state) != len(next_state):
        raise ValueError("state dimensions must match")
    return TransitionRecord(step, state, action, next_state)


def load_transition_records(path: Path) -> tuple[TransitionRecord, ...]:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"transition artifact missing or empty: {path}")
    records: list[TransitionRecord] = []
    previous_step: int | None = None
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line:
            continue
        try:
            value = json.loads(line)
            record = _parse_record(value, previous_step)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise ValueError(
                f"invalid transition record at line {line_number}: {error}"
            ) from error
        if records and (
            len(record.state) != len(records[0].state)
            or len(record.action) != len(records[0].action)
        ):
            raise ValueError("transition dimensions must be consistent")
        records.append(record)
        previous_step = record.step
    if not records:
        raise ValueError(f"transition artifact missing or empty: {path}")
    return tuple(records)


class TransitionProbe:
    def __init__(self, config: TransitionProbeConfig | None = None) -> None:
        self.config = config or TransitionProbeConfig()
        self._weights: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._state_dim: int | None = None
        self._action_dim: int | None = None

    @property
    def fitted(self) -> bool:
        return self._weights is not None

    def fit(
        self,
        records: tuple[TransitionRecord, ...]
        | list[TransitionRecord]
        | tuple[dict[str, Any], ...]
        | list[dict[str, Any]],
    ) -> None:
        if not records:
            raise ValueError("transition records must not be empty")
        parsed_records: list[TransitionRecord] = []
        previous_step: int | None = None
        for value in records:
            parsed = (
                _parse_record(value, previous_step)
                if isinstance(value, dict)
                else value
            )
            parsed_records.append(parsed)
            previous_step = parsed.step
        records = parsed_records
        first = records[0]
        state_dim = len(first.state)
        action_dim = len(first.action)
        if state_dim == 0 or action_dim == 0:
            raise ValueError("transition dimensions must be positive")
        if any(
            len(record.state) != state_dim
            or len(record.action) != action_dim
            or len(record.next_state) != state_dim
            for record in records
        ):
            raise ValueError("transition dimensions must be consistent")
        features = np.asarray(
            [(*record.state, *record.action, 1.0) for record in records],
            dtype=np.float64,
        )
        targets = np.asarray(
            [record.next_state for record in records], dtype=np.float64
        )
        regularizer = np.eye(features.shape[1], dtype=np.float64) * self.config.ridge
        weights = np.linalg.solve(
            features.T @ features + regularizer, features.T @ targets
        )
        residuals = targets - features @ weights
        center = np.median(residuals, axis=0)
        scale = 1.4826 * np.median(np.abs(residuals - center), axis=0)
        scale = np.maximum(scale, self.config.scale_floor)
        self._weights = weights
        self._scale = scale
        self._state_dim = state_dim
        self._action_dim = action_dim

    def score(self, record: TransitionRecord | dict[str, Any]) -> float:
        if self._weights is None or self._scale is None:
            raise RuntimeError("transition probe is not fitted")
        parsed = (
            _parse_record(record, None)
            if isinstance(record, dict)
            else record
        )
        if (
            len(parsed.state) != self._state_dim
            or len(parsed.action) != self._action_dim
            or len(parsed.next_state) != self._state_dim
        ):
            raise ValueError("transition dimensions do not match fitted probe")
        features = np.asarray(
            [(*parsed.state, *parsed.action, 1.0)], dtype=np.float64
        )
        target = np.asarray(parsed.next_state, dtype=np.float64)
        residual = (target - features @ self._weights)[0] / self._scale
        value = float(np.mean(np.square(residual)))
        if not math.isfinite(value):
            raise ValueError("transition score is not finite")
        return value

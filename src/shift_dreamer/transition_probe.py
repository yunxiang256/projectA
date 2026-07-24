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



@dataclass(frozen=True)
class KNNTransitionProbeConfig:
    """Configuration for a non-parametric action-conditioned probe."""

    k: int = 8
    target: str = "next_state"
    reference_capacity: int = 4096
    feature_scale_floor: float = 1e-3
    residual_scale_floor: float = 1e-4

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError("k must be positive")
        if self.target not in {"next_state", "delta"}:
            raise ValueError("target must be next_state or delta")
        if self.reference_capacity <= 0:
            raise ValueError("reference_capacity must be positive")
        if (
            not math.isfinite(self.feature_scale_floor)
            or self.feature_scale_floor <= 0
        ):
            raise ValueError("feature_scale_floor must be finite and positive")
        if (
            not math.isfinite(self.residual_scale_floor)
            or self.residual_scale_floor <= 0
        ):
            raise ValueError("residual_scale_floor must be finite and positive")


class KNNTransitionProbe:
    """A deterministic k-nearest-neighbor transition residual probe.

    The reference set is stationary data collected before any shift. Scores are
    normalized by leave-one-out residual scale, so the probe does not require
    oracle labels at inference time.
    """

    def __init__(self, config: KNNTransitionProbeConfig | None = None) -> None:
        self.config = config or KNNTransitionProbeConfig()
        self._features: np.ndarray | None = None
        self._targets: np.ndarray | None = None
        self._feature_scale: np.ndarray | None = None
        self._residual_scale: np.ndarray | None = None
        self._state_dim: int | None = None
        self._action_dim: int | None = None

    @property
    def fitted(self) -> bool:
        return self._features is not None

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
        first = parsed_records[0]
        state_dim = len(first.state)
        action_dim = len(first.action)
        if any(
            len(item.state) != state_dim
            or len(item.action) != action_dim
            or len(item.next_state) != state_dim
            for item in parsed_records
        ):
            raise ValueError("transition dimensions must be consistent")
        features = np.asarray(
            [(*item.state, *item.action) for item in parsed_records],
            dtype=np.float64,
        )
        targets = np.asarray(
            [
                (
                    np.asarray(item.next_state, dtype=np.float64)
                    - np.asarray(item.state, dtype=np.float64)
                    if self.config.target == "delta"
                    else item.next_state
                )
                for item in parsed_records
            ],
            dtype=np.float64,
        )
        feature_scale = 1.4826 * np.median(
            np.abs(features - np.median(features, axis=0)), axis=0
        )
        feature_scale = np.maximum(
            feature_scale, self.config.feature_scale_floor
        )
        normalized = features / feature_scale
        residuals: list[np.ndarray] = []
        for index, query in enumerate(normalized):
            distances = np.sum(np.square(normalized - query), axis=1)
            distances[index] = np.inf
            count = min(self.config.k, len(parsed_records) - 1)
            if count == 0:
                residuals.append(np.zeros(state_dim, dtype=np.float64))
                continue
            neighbors = np.argpartition(distances, count - 1)[:count]
            prediction = np.mean(targets[neighbors], axis=0)
            residuals.append(targets[index] - prediction)
        residual_array = np.asarray(residuals, dtype=np.float64)
        center = np.median(residual_array, axis=0)
        residual_scale = 1.4826 * np.median(
            np.abs(residual_array - center), axis=0
        )
        residual_scale = np.maximum(
            residual_scale, self.config.residual_scale_floor
        )
        self._features = normalized
        self._targets = targets
        self._feature_scale = feature_scale
        self._residual_scale = residual_scale
        self._state_dim = state_dim
        self._action_dim = action_dim
        if len(normalized) > self.config.reference_capacity:
            self._features = normalized[-self.config.reference_capacity :]
            self._targets = targets[-self.config.reference_capacity :]

    @property
    def reference_size(self) -> int:
        if self._features is None:
            raise RuntimeError("transition probe is not fitted")
        return len(self._features)

    def add_reference(
        self,
        record: TransitionRecord | dict[str, Any],
        *,
        capacity: int | None = None,
    ) -> None:
        if (
            self._features is None
            or self._targets is None
            or self._feature_scale is None
        ):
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
        feature = np.asarray(
            [*parsed.state, *parsed.action], dtype=np.float64
        ) / self._feature_scale
        target = np.asarray(parsed.next_state, dtype=np.float64)
        if self.config.target == "delta":
            target = target - np.asarray(parsed.state, dtype=np.float64)
        self._features = np.vstack((self._features, feature))
        self._targets = np.vstack((self._targets, target))
        max_size = capacity or self.config.reference_capacity
        if max_size <= 0:
            raise ValueError("capacity must be positive")
        if len(self._features) > max_size:
            self._features = self._features[-max_size:]
            self._targets = self._targets[-max_size:]

    def _prediction(
        self, state: tuple[float, ...], action: tuple[float, ...]
    ) -> np.ndarray:
        if (
            self._features is None
            or self._targets is None
            or self._feature_scale is None
        ):
            raise RuntimeError("transition probe is not fitted")
        query = np.asarray([*state, *action], dtype=np.float64)
        normalized_query = query / self._feature_scale
        distances = np.sum(
            np.square(self._features - normalized_query), axis=1
        )
        count = min(self.config.k, len(self._features))
        neighbors = np.argpartition(distances, count - 1)[:count]
        return np.mean(self._targets[neighbors], axis=0)

    def score(self, record: TransitionRecord | dict[str, Any]) -> float:
        if self._residual_scale is None:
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
        prediction = self._prediction(parsed.state, parsed.action)
        target = np.asarray(parsed.next_state, dtype=np.float64)
        if self.config.target == "delta":
            target = target - np.asarray(parsed.state, dtype=np.float64)
        residual = (target - prediction) / self._residual_scale
        value = float(np.mean(np.square(residual)))
        if not math.isfinite(value):
            raise ValueError("transition score is not finite")
        return value

    def calibration_threshold(
        self,
        records: tuple[TransitionRecord, ...]
        | list[TransitionRecord]
        | tuple[dict[str, Any], ...]
        | list[dict[str, Any]],
        *,
        quantile: float = 0.999,
    ) -> float:
        if not 0 < quantile < 1:
            raise ValueError("quantile must be between zero and one")
        if not records:
            raise ValueError("calibration records must not be empty")
        scores = np.asarray([self.score(item) for item in records])
        rank = max(1, math.ceil((len(scores) + 1) * quantile)) - 1
        rank = min(rank, len(scores) - 1)
        return float(np.partition(scores, rank)[rank])

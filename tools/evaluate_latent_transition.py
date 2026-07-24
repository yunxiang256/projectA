"""Evaluate a frozen action-conditioned latent transition artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from shift_dreamer.latent_transition import (
    LatentTransitionRecord,
    load_latent_records,
)
from tools.evaluate_transition_probe import _rank_auc


@dataclass(frozen=True)
class LatentTransitionEvalConfig:
    knn_k: int = 3
    calibration_quantile: float = 0.999
    persistence: int = 3
    include_scalar_residuals: bool = True
    auroc_min: float = 0.85
    false_alarm_rate_max: float = 1.0
    delay_max: int = 500

    def __post_init__(self) -> None:
        if self.knn_k <= 0:
            raise ValueError("knn_k must be positive")
        if not 0 < self.calibration_quantile < 1:
            raise ValueError("calibration_quantile must be between zero and one")
        if self.persistence <= 0:
            raise ValueError("persistence must be positive")
        if not 0 <= self.auroc_min <= 1:
            raise ValueError("auroc_min must be between zero and one")
        if self.false_alarm_rate_max < 0 or self.delay_max < 0:
            raise ValueError("gate limits must be non-negative")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _target(
    record: LatentTransitionRecord, scalar_fields: frozenset[str]
) -> np.ndarray:
    values = list(np.asarray(record.posterior_next) - np.asarray(record.prior_next))
    if "reward_error" in scalar_fields:
        if record.reward_error is None:
            raise ValueError("reward_error missing from latent residual target")
        values.append(record.reward_error)
    if "continuation_error" in scalar_fields:
        if record.continuation_error is None:
            raise ValueError("continuation_error missing from latent residual target")
        values.append(record.continuation_error)
    target = np.asarray(values, dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("latent residual target must be finite")
    return target


class _LatentKNN:
    def __init__(
        self,
        records: list[LatentTransitionRecord],
        k: int,
        scalar_fields: frozenset[str],
    ) -> None:
        if len(records) <= k:
            raise ValueError("training records must exceed knn_k")
        self._scalar_fields = scalar_fields
        features = np.asarray(
            [(*record.posterior, *record.action) for record in records],
            dtype=np.float64,
        )
        center = np.median(features, axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(features - center), axis=0), 1e-3)
        self._feature_center = center
        self._feature_scale = scale
        self._features = (features - center) / scale
        self._targets = np.asarray(
            [_target(record, scalar_fields) for record in records],
            dtype=np.float64,
        )
        residuals = []
        for index in range(len(records)):
            distances = np.sum((self._features - self._features[index]) ** 2, axis=1)
            distances[index] = np.inf
            neighbors = np.argpartition(distances, k)[:k]
            residuals.append(self._targets[index] - self._targets[neighbors].mean(0))
        residual_array = np.asarray(residuals)
        residual_center = np.median(residual_array, axis=0)
        self._residual_scale = np.maximum(
            1.4826 * np.median(np.abs(residual_array - residual_center), axis=0),
            1e-4,
        )
        self._k = k

    def score(self, record: LatentTransitionRecord) -> float:
        feature = np.asarray([*record.posterior, *record.action], dtype=np.float64)
        feature = (feature - self._feature_center) / self._feature_scale
        distances = np.sum((self._features - feature) ** 2, axis=1)
        neighbors = np.argpartition(distances, self._k)[: self._k]
        residual = (
            _target(record, self._scalar_fields) - self._targets[neighbors].mean(0)
        ) / self._residual_scale
        value = float(np.mean(np.square(residual)))
        if not math.isfinite(value):
            raise ValueError("latent transition score is not finite")
        return value


def _boundaries(
    records: list[LatentTransitionRecord],
    scores: list[float],
    threshold: float,
    persistence: int,
) -> list[int]:
    boundaries: list[int] = []
    streak = 0
    for record, score in zip(records, scores, strict=True):
        streak = streak + 1 if score >= threshold else 0
        if streak >= persistence:
            boundaries.append(record.step)
            streak = 0
    return boundaries


def evaluate_latent_transition(
    train_path: Path,
    calibration_path: Path,
    eval_path: Path,
    shift_step: int | None,
    config: LatentTransitionEvalConfig | None = None,
) -> dict[str, object]:
    config = config or LatentTransitionEvalConfig()
    train = list(load_latent_records(train_path))
    calibration = list(load_latent_records(calibration_path))
    evaluation = list(load_latent_records(eval_path))
    scalar_fields = frozenset(
        field
        for field in ("reward_error", "continuation_error")
        if config.include_scalar_residuals
        and all(
            getattr(record, field) is not None
            for record in (*train, *calibration, *evaluation)
        )
    )
    probe = _LatentKNN(train, config.knn_k, scalar_fields)
    calibration_scores = [probe.score(record) for record in calibration]
    rank = (
        max(1, math.ceil((len(calibration_scores) + 1) * config.calibration_quantile))
        - 1
    )
    threshold = float(
        sorted(calibration_scores)[min(rank, len(calibration_scores) - 1)]
    )
    scores = [probe.score(record) for record in evaluation]
    boundaries = _boundaries(evaluation, scores, threshold, config.persistence)
    if shift_step is None:
        negative: list[float] = []
        positive: list[float] = []
        pre_boundaries = boundaries
        post_boundaries: list[int] = []
        false_alarm_rate = len(boundaries) * 10000.0 / max(1, len(evaluation))
    else:
        negative = [
            score
            for record, score in zip(evaluation, scores, strict=True)
            if record.step < shift_step
        ]
        positive = [
            score
            for record, score in zip(evaluation, scores, strict=True)
            if record.step >= shift_step
        ]
        pre_boundaries = [step for step in boundaries if step < shift_step]
        post_boundaries = [step for step in boundaries if step >= shift_step]
        false_alarm_rate = (
            len(pre_boundaries)
            * 10000.0
            / max(1, sum(record.step < shift_step for record in evaluation))
        )
    auroc = _rank_auc(negative, positive)
    first = post_boundaries[0] if post_boundaries else None
    delay = first - shift_step if first is not None and shift_step is not None else None
    missing = shift_step is not None and first is None
    passes = (
        (shift_step is None or (auroc is not None and auroc >= config.auroc_min))
        and false_alarm_rate <= config.false_alarm_rate_max
        and not missing
        and (delay is None or delay <= config.delay_max)
    )
    return {
        "train_count": len(train),
        "calibration_count": len(calibration),
        "evaluation_count": len(evaluation),
        "train_sha256": _sha256(train_path),
        "calibration_sha256": _sha256(calibration_path),
        "evaluation_sha256": _sha256(eval_path),
        "threshold": threshold,
        "include_scalar_residuals": bool(scalar_fields),
        "scalar_residual_fields": sorted(scalar_fields),
        "boundaries": boundaries,
        "auroc": auroc,
        "false_alarm_rate_per_10k": false_alarm_rate,
        "first_detection_delay": delay,
        "missing_boundary": missing,
        "post_extra_alarms": max(0, len(post_boundaries) - 1),
        "passes_latent_gate": passes,
        "config": asdict(config),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--shift-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_latent_transition(
        args.train, args.calibration, args.eval, args.shift_step
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["passes_latent_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

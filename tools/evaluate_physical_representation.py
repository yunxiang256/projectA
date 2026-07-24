"""Evaluate physically derived transition representations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shift_dreamer.physical_representation import (
    RepresentationMode,
    derive_target,
)
from shift_dreamer.transition_probe import TransitionRecord, load_transition_records
from tools.evaluate_transition_probe import _rank_auc


@dataclass(frozen=True)
class PhysicalRepresentationEvalConfig:
    knn_k: int = 3
    velocity_dim: int | None = None
    calibration_quantile: float = 0.999
    persistence: int = 3
    auroc_min: float = 0.85
    false_alarm_rate_max: float = 1.0
    delay_max: int = 500

    def __post_init__(self) -> None:
        if self.knn_k <= 0:
            raise ValueError("knn_k must be positive")
        if self.velocity_dim is not None and self.velocity_dim <= 0:
            raise ValueError("velocity_dim must be positive")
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


class _RepresentationKNN:
    def __init__(
        self,
        records: list[TransitionRecord],
        mode: RepresentationMode,
        k: int,
        velocity_dim: int | None,
    ) -> None:
        if not records:
            raise ValueError("training records must not be empty")
        self.mode = mode
        self.k = k
        self.velocity_dim = velocity_dim
        features = np.asarray(
            [(*r.state, *r.action) for r in records], dtype=np.float64
        )
        if not np.isfinite(features).all():
            raise ValueError("training features must be finite")
        center = np.median(features, axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(features - center), axis=0), 1e-3)
        self._feature_center = center
        self._feature_scale = scale
        usable = records
        if mode == "second_difference":
            usable = records[1:]
        if len(usable) <= k:
            raise ValueError("training records must exceed knn_k")
        self._records = usable
        usable_indices = (
            range(1, len(records))
            if mode == "second_difference"
            else range(len(records))
        )
        self._features = np.asarray(
            [(features[index] - center) / scale for index in usable_indices],
            dtype=np.float64,
        )
        self._targets = np.asarray(
            [
                derive_target(
                    record,
                    mode,
                    records[index - 1] if mode == "second_difference" else None,
                    velocity_dim,
                )
                for index, record in enumerate(records)
                if mode != "second_difference" or index > 0
            ],
            dtype=np.float64,
        )
        residuals = []
        for index, _record in enumerate(usable):
            distances = np.sum((self._features - self._features[index]) ** 2, axis=1)
            distances[index] = np.inf
            neighbors = np.argpartition(distances, self.k)[: self.k]
            residuals.append(
                self._targets[index] - self._targets[neighbors].mean(axis=0)
            )
        residuals_array = np.asarray(residuals)
        residual_center = np.median(residuals_array, axis=0)
        self._residual_scale = np.maximum(
            1.4826 * np.median(np.abs(residuals_array - residual_center), axis=0),
            1e-4,
        )

    def score(
        self, record: TransitionRecord, previous: TransitionRecord | None = None
    ) -> float:
        target = np.asarray(
            derive_target(record, self.mode, previous, self.velocity_dim),
            dtype=np.float64,
        )
        feature = np.asarray([*record.state, *record.action], dtype=np.float64)
        feature = (feature - self._feature_center) / self._feature_scale
        distances = np.sum((self._features - feature) ** 2, axis=1)
        neighbors = np.argpartition(distances, self.k)[: self.k]
        residual = (
            target - self._targets[neighbors].mean(axis=0)
        ) / self._residual_scale
        value = float(np.mean(np.square(residual)))
        if not math.isfinite(value):
            raise ValueError("representation score is not finite")
        return value


def _scores(
    probe: _RepresentationKNN,
    records: list[TransitionRecord],
    previous: TransitionRecord | None,
) -> list[float]:
    scores: list[float] = []
    prior = previous
    for record in records:
        contiguous = (
            prior is not None
            and record.step == prior.step + 1
            and np.allclose(
                np.asarray(prior.next_state),
                np.asarray(record.state),
                rtol=0.0,
                atol=1e-6,
            )
        )
        if probe.mode == "second_difference" and not contiguous:
            scores.append(0.0)
        else:
            scores.append(probe.score(record, prior))
        prior = record
    return scores


def _boundaries(
    records: list[TransitionRecord],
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


def _evaluate_mode(
    train: list[TransitionRecord],
    calibration: list[TransitionRecord],
    evaluation: list[TransitionRecord],
    shift_step: int | None,
    mode: RepresentationMode,
    config: PhysicalRepresentationEvalConfig,
) -> dict[str, Any]:
    probe = _RepresentationKNN(train, mode, config.knn_k, config.velocity_dim)
    calibration_scores = _scores(
        probe, calibration, train[-1] if mode == "second_difference" else None
    )
    rank = (
        max(1, math.ceil((len(calibration_scores) + 1) * config.calibration_quantile))
        - 1
    )
    threshold = float(
        sorted(calibration_scores)[min(rank, len(calibration_scores) - 1)]
    )
    scores = _scores(
        probe, evaluation, calibration[-1] if mode == "second_difference" else None
    )
    boundaries = _boundaries(evaluation, scores, threshold, config.persistence)
    if shift_step is None:
        negative: list[float] = []
        positive: list[float] = []
        pre_boundaries = boundaries
        post_boundaries: list[int] = []
        false_alarm_rate = len(pre_boundaries) * 10000.0 / max(1, len(evaluation))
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
        "mode": mode,
        "threshold": threshold,
        "boundaries": boundaries,
        "auroc": auroc,
        "false_alarm_rate_per_10k": false_alarm_rate,
        "first_detection_delay": delay,
        "missing_boundary": missing,
        "post_extra_alarms": max(0, len(post_boundaries) - 1),
        "passes_hard_gate": passes,
    }


def evaluate_representations(
    train_path: Path,
    calibration_path: Path,
    eval_path: Path,
    shift_step: int | None,
    modes: tuple[RepresentationMode, ...] = (
        "delta",
        "velocity_delta",
        "position_delta",
        "second_difference",
    ),
    config: PhysicalRepresentationEvalConfig | None = None,
) -> dict[str, object]:
    config = config or PhysicalRepresentationEvalConfig()
    train = list(load_transition_records(train_path))
    calibration = list(load_transition_records(calibration_path))
    evaluation = list(load_transition_records(eval_path))
    results = {
        mode: _evaluate_mode(train, calibration, evaluation, shift_step, mode, config)
        for mode in modes
    }
    return {
        "train_count": len(train),
        "calibration_count": len(calibration),
        "evaluation_count": len(evaluation),
        "train_sha256": _sha256(train_path),
        "calibration_sha256": _sha256(calibration_path),
        "evaluation_sha256": _sha256(eval_path),
        "shift_step": shift_step,
        "modes": results,
        "config": asdict(config),
        "passes_representation_gate": any(
            bool(result["passes_hard_gate"]) for result in results.values()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--shift-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_representations(
        args.train, args.calibration, args.eval, args.shift_step
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["passes_representation_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

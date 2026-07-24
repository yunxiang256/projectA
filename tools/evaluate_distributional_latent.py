"""Evaluate distributional RSSM transition artifacts without oracle metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from shift_dreamer.distributional_latent import (
    DistributionalLatentRecord,
    categorical_js_divergence,
    flatten_logits,
    load_distributional_records,
)


@dataclass(frozen=True)
class DistributionalLatentEvalConfig:
    knn_k: int = 3
    calibration_quantile: float = 0.999
    persistence: int = 3
    cusum_drift: float = 0.5
    cusum_threshold: float = 8.0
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
        if self.cusum_drift < 0 or self.cusum_threshold <= 0:
            raise ValueError("CUSUM parameters must be non-negative and positive")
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


def _rank_auc(negative: list[float], positive: list[float]) -> float | None:
    if not negative or not positive:
        return None
    values = np.asarray([*negative, *positive], dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    n_negative = len(negative)
    n_positive = len(positive)
    positive_rank_sum = float(ranks[n_negative:].sum())
    return (positive_rank_sum - n_positive * (n_positive + 1) / 2) / (
        n_negative * n_positive
    )


def _robust_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


class _ReferenceBank:
    def __init__(self, records: list[DistributionalLatentRecord], k: int) -> None:
        if len(records) <= k:
            raise ValueError("training records must exceed knn_k")
        self._k = k
        features = np.asarray(
            [(*record.posterior_deter, *record.action) for record in records],
            dtype=np.float64,
        )
        self._feature_center = np.median(features, axis=0)
        self._feature_scale = np.maximum(
            1.4826 * np.median(np.abs(features - self._feature_center), axis=0),
            1e-3,
        )
        self._features = (features - self._feature_center) / self._feature_scale
        self._targets = np.asarray([self._target(record) for record in records])
        residuals = []
        for index in range(len(records)):
            distances = np.sum((self._features - self._features[index]) ** 2, axis=1)
            distances[index] = np.inf
            neighbors = np.argpartition(distances, k)[:k]
            residuals.append(self._targets[index] - self._targets[neighbors].mean(0))
        residuals_array = np.asarray(residuals)
        residual_center = np.median(residuals_array, axis=0)
        self._target_scale = np.maximum(
            1.4826 * np.median(np.abs(residuals_array - residual_center), axis=0),
            1e-4,
        )
        self._deter_dim = len(records[0].prior_deter_next)

    @staticmethod
    def _target(record: DistributionalLatentRecord) -> tuple[float, ...]:
        return (
            *record.prior_deter_next,
            *flatten_logits(record.prior_logits_next),
        )

    def score(self, record: DistributionalLatentRecord) -> dict[str, float]:
        feature = np.asarray(
            [*record.posterior_deter, *record.action], dtype=np.float64
        )
        feature = (feature - self._feature_center) / self._feature_scale
        distances = np.sum((self._features - feature) ** 2, axis=1)
        neighbors = np.argpartition(distances, self._k)[: self._k]
        residual = (
            np.asarray(self._target(record), dtype=np.float64)
            - self._targets[neighbors].mean(0)
        ) / self._target_scale
        if not np.isfinite(residual).all():
            raise ValueError("distributional transition residual is not finite")
        return {
            "deterministic": float(np.mean(np.square(residual[: self._deter_dim]))),
            "logit_reference": float(
                np.mean(np.square(residual[self._deter_dim :]))
            ),
            "categorical_js": categorical_js_divergence(
                record.prior_logits_next, record.posterior_logits_next
            ),
            **(
                {"physics": abs(record.physics_error)}
                if record.physics_error is not None
                else {}
            ),
            **(
                {"reward": abs(record.reward_error)}
                if record.reward_error is not None
                else {}
            ),
            **(
                {"continuation": abs(record.continuation_error)}
                if record.continuation_error is not None
                else {}
            ),
        }


def _aggregate(
    calibration: list[dict[str, float]], values: list[dict[str, float]]
) -> tuple[list[float], dict[str, list[float]]]:
    channels = sorted(set().union(*(item.keys() for item in calibration)))
    normalized: dict[str, list[float]] = {}
    for channel in channels:
        center, scale = _robust_scale(
            np.asarray([item[channel] for item in calibration], dtype=np.float64)
        )
        normalized[channel] = [
            max(0.0, (item[channel] - center) / scale) for item in values
        ]
    aggregate = [
        float(max(normalized[channel][index] for channel in channels))
        for index in range(len(values))
    ]
    return aggregate, normalized


def _boundaries(
    records: list[DistributionalLatentRecord],
    scores: list[float],
    threshold: float,
    drift: float,
    persistence: int,
) -> list[tuple[int, int]]:
    boundaries: list[tuple[int, int]] = []
    cusum = 0.0
    streak = 0
    for index, (record, score) in enumerate(zip(records, scores, strict=True)):
        cusum = max(0.0, cusum + score - drift)
        if cusum >= threshold:
            streak += 1
        else:
            streak = 0
        if streak >= persistence:
            boundaries.append((index, record.step))
            cusum = 0.0
            streak = 0
    return boundaries


# ``shift_step`` is an evaluation-local transition index. Artifact ``step``
# values may be global checkpoint counters and are retained only for reporting.
def evaluate_distributional_latent_records(
    train: Sequence[DistributionalLatentRecord],
    calibration: Sequence[DistributionalLatentRecord],
    evaluation: Sequence[DistributionalLatentRecord],
    shift_step: int | None,
    config: DistributionalLatentEvalConfig | None = None,
) -> dict[str, object]:
    config = config or DistributionalLatentEvalConfig()
    train = list(train)
    calibration = list(calibration)
    evaluation = list(evaluation)
    if not train or not calibration or not evaluation:
        raise ValueError("train, calibration, and evaluation must not be empty")
    bank = _ReferenceBank(train, config.knn_k)
    calibration_channels = [bank.score(record) for record in calibration]
    evaluation_channels = [bank.score(record) for record in evaluation]
    scores, normalized = _aggregate(calibration_channels, evaluation_channels)
    calibration_aggregate, _ = _aggregate(
        calibration_channels, calibration_channels
    )
    rank = (
        max(
            1,
            math.ceil(
                (len(calibration_aggregate) + 1) * config.calibration_quantile
            ),
        )
        - 1
    )
    threshold = max(
        1e-6,
        float(sorted(calibration_aggregate)[min(rank, len(calibration_aggregate) - 1)]),
    )
    boundary_events = _boundaries(
        evaluation,
        scores,
        threshold,
        config.cusum_drift,
        config.persistence,
    )
    boundaries = [step for _, step in boundary_events]
    if shift_step is None:
        negative: list[float] = []
        positive: list[float] = []
        pre_boundaries = boundary_events
        post_boundaries: list[tuple[int, int]] = []
        false_alarm_rate = len(boundaries) * 10000.0 / max(1, len(evaluation))
    else:
        negative = [
            score
            for index, score in enumerate(scores)
            if index < shift_step
        ]
        positive = [
            score
            for index, score in enumerate(scores)
            if index >= shift_step
        ]
        pre_boundaries = [
            event for event in boundary_events if event[0] < shift_step
        ]
        post_boundaries = [
            event for event in boundary_events if event[0] >= shift_step
        ]
        false_alarm_rate = len(pre_boundaries) * 10000.0 / max(1, len(negative))
    channel_auroc = {}
    for channel in sorted(normalized):
        channel_negative = [
            value
            for index, value in enumerate(normalized[channel])
            if shift_step is not None and index < shift_step
        ]
        channel_positive = [
            value
            for index, value in enumerate(normalized[channel])
            if shift_step is not None and index >= shift_step
        ]
        channel_auroc[channel] = _rank_auc(channel_negative, channel_positive)
    first = post_boundaries[0][1] if post_boundaries else None
    first_index = post_boundaries[0][0] if post_boundaries else None
    delay = (
        first_index - shift_step
        if first_index is not None and shift_step is not None
        else None
    )
    missing = shift_step is not None and first is None
    auroc = _rank_auc(negative, positive)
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
        "shift_step": shift_step,
        "threshold": threshold,
        "boundaries": boundaries,
        "auroc": auroc,
        "channel_auroc": channel_auroc,
        "false_alarm_rate_per_10k": false_alarm_rate,
        "first_detection_delay": delay,
        "missing_boundary": missing,
        "post_extra_alarms": max(0, len(post_boundaries) - 1),
        "passes_latent_gate": passes,
        "config": asdict(config),
    }


def evaluate_distributional_latent(
    train_path: Path,
    calibration_path: Path,
    eval_path: Path,
    shift_step: int | None,
    config: DistributionalLatentEvalConfig | None = None,
) -> dict[str, object]:
    report = evaluate_distributional_latent_records(
        load_distributional_records(train_path),
        load_distributional_records(calibration_path),
        load_distributional_records(eval_path),
        shift_step,
        config,
    )
    return {
        **report,
        "train_sha256": _sha256(train_path),
        "calibration_sha256": _sha256(calibration_path),
        "evaluation_sha256": _sha256(eval_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--shift-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_distributional_latent(
        args.train, args.calibration, args.eval, args.shift_step
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["passes_latent_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

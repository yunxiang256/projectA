"""Evaluate an oracle-free transition probe against a hidden shift step."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from shift_dreamer.transition_probe import (
    KNNTransitionProbe,
    KNNTransitionProbeConfig,
    TransitionProbe,
    TransitionProbeConfig,
    TransitionRecord,
    load_transition_records,
)


@dataclass(frozen=True)
class ProbeEvalConfig:
    threshold: float = 25.0
    persistence: int = 3
    warmup_steps: int = 0
    auroc_min: float = 0.85
    false_alarm_rate_max: float = 1.0
    delay_max: int = 500
    probe_mode: str = "affine"
    knn_k: int = 8
    knn_target: str = "next_state"
    calibration_quantile: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        if self.persistence <= 0 or self.warmup_steps < 0:
            raise ValueError(
                "persistence must be positive and warmup_steps non-negative"
            )
        if self.probe_mode not in {"affine", "knn"}:
            raise ValueError("probe_mode must be affine or knn")
        if self.knn_k <= 0:
            raise ValueError("knn_k must be positive")
        if self.knn_target not in {"next_state", "delta"}:
            raise ValueError("knn_target must be next_state or delta")
        if (
            self.calibration_quantile is not None
            and not 0 < self.calibration_quantile < 1
        ):
            raise ValueError("calibration_quantile must be between zero and one")
        if not 0 <= self.auroc_min <= 1:
            raise ValueError("auroc_min must be between zero and one")
        if self.false_alarm_rate_max < 0 or self.delay_max < 0:
            raise ValueError("gate limits must be non-negative")


def _rank_auc(negative: list[float], positive: list[float]) -> float | None:
    if not negative or not positive:
        return None
    values = sorted(
        [(value, 0) for value in negative] + [(value, 1) for value in positive],
        key=lambda item: item[0],
    )
    rank_sum = 0.0
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[end][0] == values[index][0]:
            end += 1
        rank_sum += sum(label for _, label in values[index:end]) * (
            index + 1 + end
        ) / 2.0
        index = end
    positives = len(positive)
    negatives = len(negative)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _boundaries(
    records: tuple[TransitionRecord, ...],
    scores: list[float],
    config: ProbeEvalConfig,
) -> list[int]:
    boundaries: list[int] = []
    streak = 0
    for record, score in zip(records, scores, strict=True):
        if record.step < config.warmup_steps:
            streak = 0
            continue
        streak = streak + 1 if score >= config.threshold else 0
        if streak >= config.persistence:
            boundaries.append(record.step)
            streak = 0
    return boundaries


def evaluate_probe(
    train_path: Path,
    eval_path: Path,
    shift_step: int | None,
    config: ProbeEvalConfig | None = None,
    probe_config: TransitionProbeConfig | KNNTransitionProbeConfig | None = None,
    calibration_path: Path | None = None,
) -> dict[str, object]:
    config = config or ProbeEvalConfig()
    train = load_transition_records(train_path)
    evaluation = load_transition_records(eval_path)
    if config.probe_mode == "knn":
        if probe_config is None:
            probe = KNNTransitionProbe(
                KNNTransitionProbeConfig(
                    k=config.knn_k, target=config.knn_target
                )
            )
        elif isinstance(probe_config, KNNTransitionProbeConfig):
            probe = KNNTransitionProbe(probe_config)
        else:
            raise TypeError("knn mode requires KNNTransitionProbeConfig")
    else:
        if probe_config is not None and not isinstance(
            probe_config, TransitionProbeConfig
        ):
            raise TypeError("affine mode requires TransitionProbeConfig")
        probe = TransitionProbe(probe_config)
    probe.fit(train)
    threshold = config.threshold
    calibration_count = 0
    if calibration_path is not None:
        calibration = load_transition_records(calibration_path)
        calibration_scores = [probe.score(record) for record in calibration]
        calibration_count = len(calibration_scores)
        quantile = config.calibration_quantile or 0.999
        rank = max(1, math.ceil((calibration_count + 1) * quantile)) - 1
        rank = min(rank, calibration_count - 1)
        threshold = float(sorted(calibration_scores)[rank])
    effective_config = replace(config, threshold=threshold)
    scores = [probe.score(record) for record in evaluation]
    boundaries = _boundaries(evaluation, scores, effective_config)
    if shift_step is None:
        negative = []
        positive = []
        pre_boundaries = boundaries
        post_boundaries: list[int] = []
    else:
        negative = [
            score for record, score in zip(evaluation, scores, strict=True)
            if record.step < shift_step
        ]
        positive = [
            score for record, score in zip(evaluation, scores, strict=True)
            if record.step >= shift_step
        ]
        pre_boundaries = [step for step in boundaries if step < shift_step]
        post_boundaries = [step for step in boundaries if step >= shift_step]
    first = post_boundaries[0] if post_boundaries else None
    delay = first - shift_step if first is not None and shift_step is not None else None
    transition_count = max(
        1, sum(record.step < (shift_step or 10**18) for record in evaluation)
    )
    false_alarm_rate = len(pre_boundaries) * 10000.0 / transition_count
    auroc = _rank_auc(negative, positive)
    missing = shift_step is not None and first is None
    passes = (
        (shift_step is None or (auroc is not None and auroc >= config.auroc_min))
        and false_alarm_rate <= config.false_alarm_rate_max
        and not missing
        and (delay is None or delay <= config.delay_max)
    )
    return {
        "train_count": len(train),
        "evaluation_count": len(evaluation),
        "probe_mode": config.probe_mode,
        "knn_target": config.knn_target,
        "calibration_count": calibration_count,
        "threshold": threshold,
        "boundaries": boundaries,
        "auroc": auroc,
        "false_alarm_rate_per_10k": false_alarm_rate,
        "first_detection_delay": delay,
        "missing_boundary": missing,
        "post_extra_alarms": max(0, len(post_boundaries) - 1),
        "passes_hard_gate": passes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--shift-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=25.0)
    parser.add_argument("--persistence", type=int, default=3)
    parser.add_argument("--mode", choices=("affine", "knn"), default="affine")
    parser.add_argument("--knn-k", type=int, default=8)
    parser.add_argument(
        "--knn-target", choices=("next_state", "delta"), default="next_state"
    )
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-quantile", type=float)
    args = parser.parse_args()
    config = ProbeEvalConfig(
        threshold=args.threshold,
        persistence=args.persistence,
        probe_mode=args.mode,
        knn_k=args.knn_k,
        knn_target=args.knn_target,
        calibration_quantile=args.calibration_quantile,
    )
    report = evaluate_probe(
        args.train,
        args.eval,
        args.shift_step,
        config,
        calibration_path=args.calibration,
    )
    report["config"] = asdict(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["passes_hard_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

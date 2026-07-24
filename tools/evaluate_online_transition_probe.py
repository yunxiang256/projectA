"""Evaluate the online conformal transition detector on public artifacts."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from shift_dreamer.online_conformal import (
    OnlineConformalCUSUM,
    OnlineConformalCUSUMConfig,
)
from shift_dreamer.transition_probe import (
    KNNTransitionProbe,
    KNNTransitionProbeConfig,
    load_transition_records,
)
from tools.evaluate_transition_probe import _rank_auc


@dataclass(frozen=True)
class OnlineProbeEvalConfig:
    knn_k: int = 3
    knn_target: str = "delta"
    drift: float = 1.0
    threshold: float = 10.0
    persistence: int = 1
    cooldown: int = 0
    pvalue_floor: float = 1e-6
    reference_update_pvalue: float = 0.2
    reference_capacity: int = 4096
    auroc_min: float = 0.85
    false_alarm_rate_max: float = 1.0
    delay_max: int = 500

    def __post_init__(self) -> None:
        if self.knn_k <= 0:
            raise ValueError("knn_k must be positive")
        if self.knn_target not in {"next_state", "delta"}:
            raise ValueError("knn_target must be next_state or delta")
        if not math.isfinite(self.drift) or self.drift < 0:
            raise ValueError("drift must be finite and non-negative")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if self.persistence <= 0:
            raise ValueError("persistence must be positive")
        if self.cooldown < 0:
            raise ValueError("cooldown must be non-negative")
        if self.reference_capacity <= 0:
            raise ValueError("reference_capacity must be positive")
        if not 0 <= self.auroc_min <= 1:
            raise ValueError("auroc_min must be between zero and one")
        if self.false_alarm_rate_max < 0 or self.delay_max < 0:
            raise ValueError("gate limits must be non-negative")


def _boundaries(events: list[Any]) -> list[int]:
    return [event.step for event in events if event.boundary]


def evaluate_online_probe(
    train_path: Path,
    calibration_path: Path,
    eval_path: Path,
    shift_step: int | None,
    config: OnlineProbeEvalConfig | None = None,
) -> dict[str, object]:
    config = config or OnlineProbeEvalConfig()
    train = load_transition_records(train_path)
    calibration = load_transition_records(calibration_path)
    evaluation = load_transition_records(eval_path)
    probe = KNNTransitionProbe(
        KNNTransitionProbeConfig(
            k=config.knn_k,
            target=config.knn_target,
            reference_capacity=config.reference_capacity,
        )
    )
    probe.fit(train)
    stream_start_step = max(record.step for record in calibration) + 1
    detector = OnlineConformalCUSUM(
        probe,
        calibration,
        OnlineConformalCUSUMConfig(
            drift=config.drift,
            threshold=config.threshold,
            persistence=config.persistence,
            cooldown=config.cooldown,
            pvalue_floor=config.pvalue_floor,
            reference_update_pvalue=config.reference_update_pvalue,
            reference_capacity=config.reference_capacity,
        ),
    )
    stream = [
        record for record in evaluation if record.step >= stream_start_step
    ]
    events = [detector.update(record) for record in stream]
    scores = [event.score for event in events]
    boundaries = _boundaries(events)
    if shift_step is None:
        negative: list[float] = []
        positive: list[float] = []
    else:
        negative = [
            score
            for record, score in zip(stream, scores, strict=True)
            if record.step < shift_step
        ]
        positive = [
            score
            for record, score in zip(stream, scores, strict=True)
            if record.step >= shift_step
        ]
    pre_boundaries = (
        boundaries
        if shift_step is None
        else [step for step in boundaries if step < shift_step]
    )
    post_boundaries = (
        []
        if shift_step is None
        else [step for step in boundaries if step >= shift_step]
    )
    first = post_boundaries[0] if post_boundaries else None
    delay = (
        first - shift_step
        if first is not None and shift_step is not None
        else None
    )
    transition_count = max(
        1,
        sum(
            record.step < (shift_step if shift_step is not None else 10**18)
            for record in stream
        ),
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
        "calibration_count": len(calibration),
        "evaluation_count": len(evaluation),
        "stream_start_step": stream_start_step,
        "stream_count": len(stream),
        "boundaries": boundaries,
        "auroc": auroc,
        "false_alarm_rate_per_10k": false_alarm_rate,
        "first_detection_delay": delay,
        "missing_boundary": missing,
        "post_extra_alarms": max(0, len(post_boundaries) - 1),
        "passes_hard_gate": passes,
        "config": asdict(config),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--shift-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument(
        "--knn-target", choices=("next_state", "delta"), default="delta"
    )
    parser.add_argument("--drift", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--persistence", type=int, default=1)
    args = parser.parse_args()
    config = OnlineProbeEvalConfig(
        knn_k=args.knn_k,
        knn_target=args.knn_target,
        drift=args.drift,
        threshold=args.threshold,
        persistence=args.persistence,
    )
    report = evaluate_online_probe(
        args.train,
        args.calibration,
        args.eval,
        args.shift_step,
        config,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if report["passes_hard_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

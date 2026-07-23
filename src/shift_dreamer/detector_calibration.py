"""Replay and evaluate detector event logs without oracle leakage."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from .detector import CHANNELS, DetectorConfig, MultiChannelCUSUM

EVENT_KEYS = {
    "step",
    "env_index",
    "residuals",
    "change_probability",
    "dominant_channel",
    "boundary",
    "regime",
    "diagnostics",
}
BASE_DIAGNOSTIC_KEYS = {
    *(f"{channel}/z" for channel in CHANNELS),
    *(f"{channel}/cusum" for channel in CHANNELS),
    "armed",
    "cooldown_remaining",
}
FAST_DIAGNOSTIC_KEYS = BASE_DIAGNOSTIC_KEYS | {
    *(f"{channel}/cusum_pos" for channel in CHANNELS),
    *(f"{channel}/cusum_neg" for channel in CHANNELS),
}
TWO_SIDED_DIAGNOSTIC_KEYS = FAST_DIAGNOSTIC_KEYS
SLOW_DIAGNOSTIC_KEYS = FAST_DIAGNOSTIC_KEYS | {
    *(f"slow/{channel}/{name}" for channel in CHANNELS for name in (
        "z", "cusum", "cusum_pos", "cusum_neg"
    )),
}
DOMINANT_CHANNELS = {"mixed", *CHANNELS}
FORBIDDEN_ORACLE_TERMS = ("oracle", "regime_id", "factor", "scale", "schedule")


@dataclass(frozen=True)
class CalibrationCase:
    name: str
    path: Path
    shift_step: int
    slow_enabled: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("case name must not be empty")
        if self.shift_step < 0:
            raise ValueError("shift_step must be non-negative")
        if not isinstance(self.slow_enabled, bool):
            raise ValueError("slow_enabled must be boolean")


def _finite(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_event(
    event: object, previous: dict[int, int], *, slow_enabled: bool = False
) -> dict[str, object]:
    if not isinstance(event, dict):
        raise ValueError("detector event must be an object")
    encoded = json.dumps(event, sort_keys=True).lower()
    if any(term in encoded for term in FORBIDDEN_ORACLE_TERMS):
        raise ValueError("oracle metadata in detector event")
    if set(event) != EVENT_KEYS:
        raise ValueError("detector event schema")
    env_index = event["env_index"]
    step = event["step"]
    if (
        type(env_index) is not int
        or env_index < 0
        or type(step) is not int
        or step < 0
        or (env_index in previous and step <= previous[env_index])
    ):
        raise ValueError("detector steps are not monotonic")
    previous[env_index] = step
    residuals = event["residuals"]
    if not isinstance(residuals, dict) or set(residuals) != set(CHANNELS):
        raise ValueError("detector residual schema")
    if not all(_finite(value) for value in residuals.values()):
        raise ValueError("non-finite detector residual")
    if not _finite(event["change_probability"]):
        raise ValueError("non-finite detector probability")
    if event["dominant_channel"] not in DOMINANT_CHANNELS:
        raise ValueError("detector channel schema")
    if (
        type(event["boundary"]) is not bool
        or type(event["regime"]) is not int
        or event["regime"] < 0
    ):
        raise ValueError("detector event types")
    diagnostics = event["diagnostics"]
    allowed_diagnostics = (
        (SLOW_DIAGNOSTIC_KEYS,) if slow_enabled else (
            BASE_DIAGNOSTIC_KEYS,
            FAST_DIAGNOSTIC_KEYS,
        )
    )
    if not isinstance(diagnostics, dict) or set(diagnostics) not in allowed_diagnostics:
        raise ValueError("detector diagnostics schema")
    if not all(_finite(value) for value in diagnostics.values()):
        raise ValueError("non-finite detector diagnostic")
    return event


def load_events(
    path: Path, *, slow_enabled: bool = False
) -> tuple[dict[str, object], ...]:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"detector event log missing or empty: {path}")
    previous: dict[int, int] = {}
    events: list[dict[str, object]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line:
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid detector event at line {line_number}") from error
        events.append(_validate_event(decoded, previous, slow_enabled=slow_enabled))
    if not events:
        raise ValueError(f"detector event log missing or empty: {path}")
    return tuple(events)


def _rank_auc(negative: list[float], positive: list[float]) -> float | None:
    if not negative or not positive:
        return None
    values = [(value, 0) for value in negative] + [
        (value, 1) for value in positive
    ]
    values.sort(key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[end][0] == values[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += sum(label for _, label in values[index:end]) * average_rank
        index = end
    positive_count = len(positive)
    negative_count = len(negative)
    return (
        rank_sum
        - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)


def _case_metrics(
    events: tuple[dict[str, object], ...],
    shift_step: int,
    config: DetectorConfig,
    auc_horizon: int,
) -> dict[str, object]:
    by_env: dict[int, list[dict[str, object]]] = {}
    for event in events:
        by_env.setdefault(cast(int, event["env_index"]), []).append(event)
    env_metrics: list[dict[str, object]] = []
    all_boundaries: list[int] = []
    pre_events = sum(
        1 for event in events if cast(int, event["step"]) < shift_step
    )
    for records in by_env.values():
        detector = MultiChannelCUSUM(config)
        trace: list[tuple[int, float, bool]] = []
        for event in records:
            residuals = cast(dict[str, float], event["residuals"])
            result = detector.update(residuals, cast(int, event["step"]))
            trace.append((result.step, result.change_probability, result.boundary))
        boundaries = [step for step, _, boundary in trace if boundary]
        boundaries.sort()
        all_boundaries.extend(boundaries)
        pre = [step for step in boundaries if step < shift_step]
        post = [step for step in boundaries if step >= shift_step]
        first = post[0] if post else None
        post_stop = (
            first + 1 if first is not None else shift_step + auc_horizon
        )
        negative = [
            score
            for step, score, _ in trace
            if shift_step - auc_horizon <= step < shift_step
        ]
        positive = [
            score
            for step, score, _ in trace
            if shift_step <= step < min(shift_step + auc_horizon, post_stop)
        ]
        env_metrics.append(
            {
                "pre_false_alarms": len(pre),
                "first_detection_delay": (
                    first - shift_step if first is not None else None
                ),
                "missing_boundary": first is None,
                "post_extra_alarms": max(0, len(post) - 1),
                "auroc": _rank_auc(negative, positive),
            }
        )
    all_boundaries.sort()
    delays = [
        cast(int, item["first_detection_delay"])
        for item in env_metrics
        if item["first_detection_delay"] is not None
    ]
    aucs = [
        cast(float, item["auroc"])
        for item in env_metrics
        if item["auroc"] is not None
    ]
    missing = any(bool(item["missing_boundary"]) for item in env_metrics)
    return {
        "event_count": len(events),
        "env_count": len(env_metrics),
        "boundaries": all_boundaries,
        "pre_false_alarms": sum(
            cast(int, item["pre_false_alarms"]) for item in env_metrics
        ),
        "false_alarm_rate_per_10k": (
            sum(cast(int, item["pre_false_alarms"]) for item in env_metrics)
            / max(1, pre_events)
            * 10000.0
        ),
        "first_detection_delay": max(delays) if not missing else None,
        "missing_boundary": missing,
        "post_extra_alarms": sum(
            cast(int, item["post_extra_alarms"]) for item in env_metrics
        ),
        "auroc": sum(aucs) / len(aucs) if aucs else None,
    }


def evaluate_case(
    path: Path,
    shift_step: int,
    config: DetectorConfig,
    auc_horizon: int,
    *,
    slow_enabled: bool | None = None,
) -> dict[str, object]:
    if auc_horizon <= 0:
        raise ValueError("auc_horizon must be positive")
    result = _case_metrics(
        load_events(
            path,
            slow_enabled=config.slow_enabled
            if slow_enabled is None
            else slow_enabled,
        ),
        shift_step,
        config,
        auc_horizon,
    )
    result["case"] = str(path)
    result["event_digest"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _ranking_key(item: dict[str, object]) -> tuple[int, int, int, int, str]:
    aggregate = cast(dict[str, object], item["aggregate"])
    return (
        cast(int, aggregate["missing_boundaries"]),
        cast(int, aggregate["pre_false_alarms"]),
        cast(int, aggregate["post_extra_alarms"]),
        cast(int, item["score"]),
        json.dumps(item["config"], sort_keys=True),
    )


def rank_configs(
    cases: tuple[CalibrationCase, ...],
    configs: tuple[DetectorConfig, ...],
    auc_horizon: int,
) -> tuple[dict[str, object], ...]:
    if not cases:
        raise ValueError("at least one calibration case is required")
    if not configs:
        raise ValueError("at least one detector config is required")
    paths = [case.path.resolve() for case in cases]
    if len(paths) != len(set(paths)):
        raise ValueError("calibration cases must use disjoint event logs")
    loaded_cases = [
        (
            case,
            load_events(case.path, slow_enabled=case.slow_enabled),
            hashlib.sha256(case.path.read_bytes()).hexdigest(),
        )
        for case in cases
    ]
    ranked: list[dict[str, object]] = []
    for config in configs:
        per_case = []
        for case, events, event_digest in loaded_cases:
            if config.slow_enabled != case.slow_enabled:
                raise ValueError(
                    "detector config slow_enabled must match calibration case"
                )
            metrics = _case_metrics(events, case.shift_step, config, auc_horizon)
            metrics["case"] = str(case.path)
            metrics["event_digest"] = event_digest
            per_case.append({"name": case.name, **metrics})
        delays = [
            int(item["first_detection_delay"])
            for item in per_case
            if item["first_detection_delay"] is not None
        ]
        aucs = [
            float(item["auroc"])
            for item in per_case
            if item["auroc"] is not None
        ]
        aggregate = {
            "missing_boundaries": sum(
                bool(item["missing_boundary"]) for item in per_case
            ),
            "pre_false_alarms": sum(
                int(item["pre_false_alarms"]) for item in per_case
            ),
            "post_extra_alarms": sum(
                int(item["post_extra_alarms"]) for item in per_case
            ),
            "mean_detection_delay": sum(delays) / len(delays)
            if delays
            else None,
            "mean_auroc": sum(aucs) / len(aucs) if aucs else None,
        }
        missing = int(aggregate["missing_boundaries"])
        pre_false = int(aggregate["pre_false_alarms"])
        post_extra = int(aggregate["post_extra_alarms"])
        delay_penalty = sum(delays) + 1_000_000 * missing
        score = (
            missing * 10**12
            + pre_false * 10**8
            + post_extra * 10**4
            + delay_penalty
        )
        ranked.append(
            {
                "config": asdict(config),
                "cases": per_case,
                "aggregate": aggregate,
                "score": score,
            }
        )
    ranked.sort(key=_ranking_key)
    return tuple(ranked)

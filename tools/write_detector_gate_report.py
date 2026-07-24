"""Generate an evidence-only report for online residual detector smoke runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.schedule import schedule_digest, schedule_from_config
from shift_dreamer.detector import CHANNELS, DetectorConfig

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
DIAGNOSTIC_KEYS = {
    *(f"{channel}/z" for channel in CHANNELS),
    *(f"{channel}/cusum" for channel in CHANNELS),
    "armed",
    "cooldown_remaining",
}
DOMINANT_CHANNELS = {"mixed", *CHANNELS}
FORBIDDEN_ORACLE_TERMS = ("oracle", "regime_id", "factor", "scale", "schedule")


def _latest_metrics(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    merged: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            merged.update(json.loads(line))
    return merged


def _oracle_boundaries(
    run_dir: Path,
    schedule_config: dict[str, Any],
    expected_digest: str,
    expected_calls: int,
) -> set[int]:
    oracle_dir = run_dir / "oracle"
    files = sorted(oracle_dir.glob("*.jsonl")) if oracle_dir.is_dir() else []
    populated = [path for path in files if path.stat().st_size]
    if len(populated) != 1:
        raise ValueError(f"oracle log missing or ambiguous: {run_dir}")
    records = [
        json.loads(line)
        for line in populated[0].read_text(encoding="utf-8").splitlines()
        if line
    ]
    if [record.get("call") for record in records] != list(range(expected_calls)):
        raise ValueError(f"oracle call count mismatch: {run_dir}")
    schedule = schedule_from_config(schedule_config)
    transition = 0
    boundaries: set[int] = set()
    for record in records:
        if record.get("schedule_digest") != expected_digest:
            raise ValueError(f"oracle schedule digest mismatch: {run_dir}")
        if record.get("reset") is True:
            if record.get("next_step") != transition:
                raise ValueError(f"oracle reset step mismatch: {run_dir}")
            continue
        if record.get("reset") is not False:
            raise ValueError(f"oracle reset marker missing: {run_dir}")
        expected = schedule.state(transition)
        if (
            record.get("step") != expected.step
            or record.get("regime_id") != expected.regime_id
            or record.get("factor") != expected.factor
            or record.get("boundary") is not expected.boundary
            or not _finite_number(record.get("scale"))
            or not math.isclose(float(record["scale"]), expected.scale)
        ):
            raise ValueError(f"oracle state mismatch at step {transition}: {run_dir}")
        if expected.boundary:
            boundaries.add(transition)
        transition += 1
    if transition == 0:
        raise ValueError(f"oracle transition log missing: {run_dir}")
    return boundaries


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _detector_events(
    run_dir: Path,
    oracle_boundaries: set[int],
) -> dict[str, Any]:
    path = run_dir / "detector" / "events.jsonl"
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"detector event log missing: {run_dir}")
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    previous: dict[int, int] = {}
    boundary_steps: list[int] = []
    finite_values = 0
    total_values = 0
    for event in events:
        encoded = json.dumps(event, sort_keys=True).lower()
        if any(term in encoded for term in FORBIDDEN_ORACLE_TERMS):
            raise ValueError(f"oracle metadata in detector event: {run_dir}")
        if set(event) != EVENT_KEYS:
            raise ValueError(f"detector event schema mismatch: {run_dir}")
        env_index = event.get("env_index")
        step = event.get("step")
        if (
            not isinstance(env_index, int)
            or isinstance(env_index, bool)
            or env_index < 0
            or not isinstance(step, int)
            or isinstance(step, bool)
            or step < 0
            or (env_index in previous and step <= previous[env_index])
        ):
            raise ValueError(f"detector steps are not monotonic: {run_dir}")
        previous[env_index] = step
        residuals = event["residuals"]
        if not isinstance(residuals, dict) or set(residuals) != set(CHANNELS):
            raise ValueError(f"detector residual schema mismatch: {run_dir}")
        for value in residuals.values():
            total_values += 1
            if not _finite_number(value):
                raise ValueError(f"non-finite detector residual: {run_dir}")
            finite_values += 1
        if not _finite_number(event["change_probability"]):
            raise ValueError(f"non-finite detector probability: {run_dir}")
        if event["dominant_channel"] not in DOMINANT_CHANNELS:
            raise ValueError(f"detector channel mismatch: {run_dir}")
        if not isinstance(event["boundary"], bool):
            raise ValueError(f"detector boundary marker mismatch: {run_dir}")
        if not isinstance(event["regime"], int) or event["regime"] < 0:
            raise ValueError(f"detector regime mismatch: {run_dir}")
        diagnostics = event["diagnostics"]
        if not isinstance(diagnostics, dict) or set(diagnostics) != DIAGNOSTIC_KEYS:
            raise ValueError(f"detector diagnostics schema mismatch: {run_dir}")
        if not all(_finite_number(value) for value in diagnostics.values()):
            raise ValueError(f"non-finite detector diagnostics: {run_dir}")
        if event["boundary"]:
            boundary_steps.append(step)

    assigned: set[int] = set()
    delays: list[int] = []
    for oracle_step in sorted(oracle_boundaries):
        candidates = [
            step for step in boundary_steps
            if step >= oracle_step and step not in assigned
        ]
        if candidates:
            detector_step = candidates[0]
            assigned.add(detector_step)
            delays.append(detector_step - oracle_step)
    return {
        "event_count": len(events),
        "finite_rate": finite_values / total_values if total_values else 0.0,
        "oracle_boundaries": len(oracle_boundaries),
        "detector_boundaries": len(boundary_steps),
        "false_alarms": len([step for step in boundary_steps if step not in assigned]),
        "missing_boundaries": len(oracle_boundaries) - len(delays),
        "delays": delays,
    }


def _run_evidence(run_dir: Path) -> dict[str, Any]:
    if (run_dir / "exit_code.txt").read_text(encoding="utf-8").strip() != "0":
        raise ValueError(f"run did not exit successfully: {run_dir}")
    checkpoint = run_dir / "ckpt"
    if not checkpoint.is_dir() or not any(checkpoint.iterdir()):
        raise ValueError(f"checkpoint missing: {run_dir}")
    identity = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if (
        config.get("method") != "dreamerv3-online-detector"
        or identity.get("method") != config.get("method")
        or identity.get("task") != config.get("task")
        or identity.get("seed") != config.get("seed")
    ):
        raise ValueError(f"detector identity mismatch: {run_dir}")
    schedule_config = config.get("schedule")
    expected_digest = config.get("schedule_digest")
    expected_calls = config.get("steps")
    detector_config = config.get("detector_config")
    if (
        not isinstance(schedule_config, dict)
        or not isinstance(expected_digest, str)
        or type(expected_calls) is not int
        or not isinstance(detector_config, dict)
    ):
        raise ValueError(f"detector configuration missing: {run_dir}")
    schedule = schedule_from_config(schedule_config)
    if schedule_digest(schedule) != expected_digest:
        raise ValueError(f"schedule digest mismatch: {run_dir}")
    DetectorConfig(**detector_config)
    oracle_boundaries = _oracle_boundaries(
        run_dir, schedule_config, expected_digest, expected_calls
    )
    detector = _detector_events(run_dir, oracle_boundaries)
    metrics = _latest_metrics(run_dir / "metrics.jsonl")
    return {
        "task": identity["task"],
        "seed": identity["seed"],
        "schedule": schedule.name,
        "event_count": detector["event_count"],
        "finite_rate": detector["finite_rate"],
        "oracle_boundaries": detector["oracle_boundaries"],
        "detector_boundaries": detector["detector_boundaries"],
        "false_alarms": detector["false_alarms"],
        "missing_boundaries": detector["missing_boundaries"],
        "delays": detector["delays"],
        "fps": metrics.get("fps/policy", "n/a"),
    }


def write_detector_gate_report(run_dirs: list[Path], output: Path) -> None:
    if not run_dirs:
        raise ValueError("no detector runs provided")
    evidence = [_run_evidence(path) for path in sorted(run_dirs)]
    rows = [
        f"| {item['task']} | {item['seed']} | {item['schedule']} | "
        f"{item['event_count']} | {item['finite_rate']:.6f} | "
        f"{item['oracle_boundaries']} | {item['detector_boundaries']} | "
        f"{item['false_alarms']} | {item['missing_boundaries']} | "
        f"{item['delays']} | {item['fps']} | PASS |"
        for item in evidence
    ]
    text = "\n".join(
        [
            "# Gate 4A: Online DreamerV3 Residual Plumbing",
            "",
            "| Task | Seed | Schedule | residual_count | finite_rate | "
            "Oracle boundaries | Detector boundaries | False alarms | "
            "Missing boundaries | Detection delays | Policy FPS | Status |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | "
            "---: | --- | ---: | --- |",
            *rows,
            "",
            "Gate 4A result: PASS",
            "",
            "This gate verifies online residual plumbing and artifact integrity. "
            "Detection accuracy requires frozen, adequately trained checkpoint "
            "calibration and is not claimed by this smoke gate.",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_detector_gate_report(args.runs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

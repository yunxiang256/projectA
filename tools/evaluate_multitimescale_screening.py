"""Evaluate frozen detector artifacts without launching or retraining runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from shift_dreamer.detector import CONFIG_FIELDS, LEGACY_CONFIG_FIELDS, DetectorConfig
from shift_dreamer.detector_calibration import evaluate_case

HARD_AUROC = 0.85
HARD_FALSE_ALARM_RATE = 1.0
HARD_DELAY = 500
HARD_POST_EXTRA = 1
SCHEDULES = {"abrupt", "gradual"}


def _resolve(manifest: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    relative = (manifest.parent / path).resolve()
    return relative if relative.exists() else path.resolve()


def _detector_config(raw: object) -> DetectorConfig:
    if not isinstance(raw, dict):
        raise ValueError("detector config must be an object")
    fields = set(raw)
    if fields not in (set(LEGACY_CONFIG_FIELDS), set(CONFIG_FIELDS)):
        raise ValueError("detector config schema")
    return DetectorConfig(**cast(dict[str, Any], raw))


def _checkpoint_exists(run: Path) -> bool:
    latest = run / "ckpt" / "latest"
    if latest.exists():
        return True
    return any((run / "ckpt").glob("*/agent.pkl"))


def _read_exit_code(run: Path) -> int:
    path = run / "exit_code.txt"
    if not path.is_file():
        raise ValueError(f"exit code missing: {run}")
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError as error:
        raise ValueError(f"invalid exit code: {run}") from error


def _passes(metrics: dict[str, object]) -> bool:
    auroc = cast(float | None, metrics["auroc"])
    false_alarm_rate = cast(float, metrics["false_alarm_rate_per_10k"])
    missing_boundary = cast(bool, metrics["missing_boundary"])
    delay = cast(int | None, metrics["first_detection_delay"])
    post_extra_alarms = cast(int, metrics["post_extra_alarms"])
    return (
        auroc is not None
        and auroc >= HARD_AUROC
        and false_alarm_rate <= HARD_FALSE_ALARM_RATE
        and not missing_boundary
        and delay is not None
        and delay <= HARD_DELAY
        and post_extra_alarms <= HARD_POST_EXTRA
    )


def evaluate_manifest(
    manifest_path: Path,
    output_path: Path,
    detector_config_path: Path | None = None,
) -> dict[str, object]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("unsupported screening manifest")
    raw_records = payload.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError("screening manifest records must be non-empty")
    if detector_config_path is not None:
        config_payload = json.loads(
            detector_config_path.read_text(encoding="utf-8")
        )
    else:
        config_payload = payload.get("config")
    config = _detector_config(config_payload)
    auc_horizon = payload.get("auc_horizon", 1000)
    if type(auc_horizon) is not int or auc_horizon <= 0:
        raise ValueError("auc_horizon must be positive")

    records: list[dict[str, object]] = []
    errors: list[str] = []
    for index, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, dict):
            errors.append(f"record {index}: must be an object")
            continue
        try:
            raw_run = raw_record.get("run")
            raw_events = raw_record.get("events")
            schedule = raw_record.get("schedule")
            shift_step = raw_record.get("shift_step")
            task = raw_record.get("task", "unknown")
            if not isinstance(raw_run, str) or not isinstance(raw_events, str):
                raise ValueError("run and events paths are required")
            if schedule not in SCHEDULES:
                raise ValueError("schedule must be abrupt or gradual")
            if type(shift_step) is not int or shift_step < 0:
                raise ValueError("shift_step must be non-negative")
            declared_slow = raw_record.get("slow_enabled", config.slow_enabled)
            if not isinstance(declared_slow, bool):
                raise ValueError("slow_enabled must be boolean")
            if declared_slow != config.slow_enabled:
                raise ValueError("record slow_enabled does not match frozen config")
            run = _resolve(manifest_path, raw_run)
            events = _resolve(manifest_path, raw_events)
            if not _checkpoint_exists(run):
                raise ValueError(f"checkpoint missing: {run}")
            exit_code = _read_exit_code(run)
            if exit_code != 0:
                raise ValueError(f"nonzero exit code {exit_code}: {run}")
            metrics = evaluate_case(
                events,
                shift_step,
                config,
                auc_horizon,
                slow_enabled=config.slow_enabled,
            )
            metrics.pop("case", None)
            records.append(
                {
                    "run": raw_run,
                    "events": raw_events,
                    "task": task,
                    "schedule": schedule,
                    "shift_step": shift_step,
                    "event_sha256": hashlib.sha256(events.read_bytes()).hexdigest(),
                    "metrics": metrics,
                    "passes_hard_gate": _passes(metrics),
                }
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"record {index}: {error}")

    if errors:
        status = "BLOCKED_INPUT"
    elif any(
        not record["passes_hard_gate"]
        for record in records
    ):
        status = "FAIL_GRADUAL"
    else:
        status = "PASS"
    report: dict[str, object] = {
        "version": 2,
        "manifest_digest": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "config": asdict(config),
        "auc_horizon": auc_horizon,
        "criteria": {
            "auroc_min": HARD_AUROC,
            "false_alarm_rate_per_10k_max": HARD_FALSE_ALARM_RATE,
            "delay_max": HARD_DELAY,
            "post_extra_alarms_max": HARD_POST_EXTRA,
        },
        "records": records,
        "errors": errors,
        "status": status,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-config", type=Path)
    args = parser.parse_args()
    evaluate_manifest(args.manifest, args.output, args.detector_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

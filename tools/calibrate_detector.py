"""Calibrate and hold out-test detector configurations from event logs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from shift_dreamer.detector import CONFIG_FIELDS, DetectorConfig
from shift_dreamer.detector_calibration import (
    CalibrationCase,
    evaluate_case,
    rank_configs,
)


def _resolve_event_path(manifest: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    relative = (manifest.parent / path).resolve()
    return relative if relative.is_file() else path.resolve()


def _read_cases(
    manifest: Path, payload: dict[str, Any], split: str
) -> tuple[CalibrationCase, ...]:
    records = payload.get(split)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{split} must be a non-empty list")
    cases: list[CalibrationCase] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{split} case must be an object")
        name = record.get("name")
        raw_path = record.get("events")
        shift_step = record.get("shift_step")
        slow_enabled = record.get("slow_enabled", False)
        if not isinstance(name, str) or not isinstance(raw_path, str):
            raise ValueError(f"{split} case identity")
        if type(shift_step) is not int or shift_step < 0:
            raise ValueError(f"{split} shift_step")
        if not isinstance(slow_enabled, bool):
            raise ValueError(f"{split} slow_enabled")
        cases.append(
            CalibrationCase(
                name=name,
                path=_resolve_event_path(manifest, raw_path),
                shift_step=shift_step,
                slow_enabled=slow_enabled,
            )
        )
    return tuple(cases)


def _read_grid(payload: dict[str, Any]) -> tuple[DetectorConfig, ...]:
    grid = payload.get("grid", {})
    if not isinstance(grid, dict):
        raise ValueError("grid must be an object")
    defaults = asdict(DetectorConfig())
    unknown = set(grid) - set(CONFIG_FIELDS)
    if unknown:
        raise ValueError(f"unknown detector grid fields: {sorted(unknown)}")
    values: list[list[Any]] = []
    for field in CONFIG_FIELDS:
        options = grid.get(field, [defaults[field]])
        if not isinstance(options, list) or not options:
            raise ValueError(f"grid field {field} must be a non-empty list")
        values.append(options)
    configs = tuple(
        DetectorConfig(**dict(zip(CONFIG_FIELDS, combination, strict=True)))
        for combination in itertools.product(*values)
    )
    if not configs:
        raise ValueError("grid produced no detector configs")
    return configs


def _aggregate(results: tuple[dict[str, object], ...]) -> dict[str, object]:
    delays = [
        int(cast(int, result["first_detection_delay"]))
        for result in results
        if result["first_detection_delay"] is not None
    ]
    aucs = [
        float(cast(float, result["auroc"]))
        for result in results
        if result["auroc"] is not None
    ]
    return {
        "missing_boundaries": sum(
            bool(result["missing_boundary"]) for result in results
        ),
        "pre_false_alarms": sum(
            int(cast(int, result["pre_false_alarms"])) for result in results
        ),
        "post_extra_alarms": sum(
            int(cast(int, result["post_extra_alarms"])) for result in results
        ),
        "mean_detection_delay": sum(delays) / len(delays) if delays else None,
        "mean_auroc": sum(aucs) / len(aucs) if aucs else None,
    }


def run_calibration(manifest_path: Path, output_path: Path) -> dict[str, object]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("unsupported calibration manifest")
    auc_horizon = payload.get("auc_horizon")
    if type(auc_horizon) is not int or auc_horizon <= 0:
        raise ValueError("auc_horizon must be positive")
    calibration = _read_cases(manifest_path, payload, "calibration")
    validation = _read_cases(manifest_path, payload, "validation")
    all_paths = [case.path.resolve() for case in calibration + validation]
    if len(all_paths) != len(set(all_paths)):
        raise ValueError("calibration and validation splits must be disjoint")
    configs = _read_grid(payload)
    ranked = rank_configs(calibration, configs, auc_horizon)
    top_k = payload.get("top_k", 3)
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be positive")
    selected = ranked[:top_k]
    validation_reports: list[dict[str, object]] = []
    for rank, item in enumerate(selected, start=1):
        config = DetectorConfig(**cast(dict[str, Any], item["config"]))
        results = tuple(
            {
                "name": case.name,
                **evaluate_case(
                    case.path,
                    case.shift_step,
                    config,
                    auc_horizon,
                    slow_enabled=case.slow_enabled,
                ),
            }
            for case in validation
        )
        validation_reports.append(
            {
                "rank": rank,
                "ranking_source": "calibration",
                "config": asdict(config),
                "cases": results,
                "aggregate": _aggregate(results),
            }
        )
    report: dict[str, object] = {
        "version": 1,
        "manifest_digest": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "auc_horizon": auc_horizon,
        "candidate_count": len(configs),
        "calibration": ranked,
        "validation": validation_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_calibration(args.manifest, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

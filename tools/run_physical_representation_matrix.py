"""Run the frozen physical-representation matrix on existing artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tools.evaluate_physical_representation import (
    PhysicalRepresentationEvalConfig,
    evaluate_representations,
)

SHIFT_ARTIFACTS = (
    ("mass3", "probe-mass3"),
    ("gravity", "probe-gravity"),
    ("friction", "probe-friction"),
    ("actuator_gain", "probe-actuator_gain"),
)


def _find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"expected one artifact for {pattern}, found {len(matches)}")
    return matches[0]


def run_matrix(root: Path, shift_step: int, velocity_dim: int) -> dict[str, Any]:
    split = root / "outputs" / "transition_probe_gate_delta" / "splits"
    config = PhysicalRepresentationEvalConfig(velocity_dim=velocity_dim)
    shift_reports: list[dict[str, Any]] = []
    stationary_reports: list[dict[str, Any]] = []
    for factor, directory_name in SHIFT_ARTIFACTS:
        train = split / f"{factor}-train.jsonl"
        calibration = split / f"{factor}-calibration.jsonl"
        evaluation = _find_one(
            root / "outputs" / directory_name,
            "*/trajectory/env000-instance001.jsonl",
        )
        shift_reports.append(
            {
                "factor": factor,
                "report": evaluate_representations(
                    train,
                    calibration,
                    evaluation,
                    shift_step,
                    config=config,
                ),
            }
        )
    stationary_root = root / "outputs" / "probe-stationary-seeds"
    for trajectory in sorted(
        stationary_root.glob("*/trajectory/env000-instance001.jsonl")
    ):
        run_name = trajectory.parent.parent.name
        train = split / f"{run_name}-train.jsonl"
        calibration = split / f"{run_name}-calibration.jsonl"
        stationary_reports.append(
            {
                "run": run_name,
                "report": evaluate_representations(
                    train,
                    calibration,
                    trajectory,
                    None,
                    config=config,
                ),
            }
        )
    modes = tuple(shift_reports[0]["report"]["modes"])
    mode_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        shift_pass = all(
            item["report"]["modes"][mode]["passes_hard_gate"] for item in shift_reports
        )
        stationary_pass = all(
            item["report"]["modes"][mode]["passes_hard_gate"]
            for item in stationary_reports
        )
        mode_summary[mode] = {
            "all_shift_pass": shift_pass,
            "all_stationary_pass": stationary_pass,
            "passes_representation_gate": shift_pass and stationary_pass,
        }
    return {
        "config": {
            "shift_step": shift_step,
            "velocity_dim": velocity_dim,
        },
        "shift_reports": shift_reports,
        "stationary_reports": stationary_reports,
        "mode_summary": mode_summary,
        "passes_representation_gate": any(
            summary["passes_representation_gate"] for summary in mode_summary.values()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shift-step", type=int, default=1050)
    parser.add_argument("--velocity-dim", type=int, default=2)
    args = parser.parse_args()
    report = run_matrix(args.root, args.shift_step, args.velocity_dim)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["passes_representation_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

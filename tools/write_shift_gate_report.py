"""Generate an evidence-only report for deterministic DMC shift runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.schedule import (
    abrupt_schedule,
    gradual_schedule,
    schedule_digest,
    schedule_from_config,
)

SCREENING_TASKS = (
    "dmc_cartpole_swingup",
    "dmc_walker_walk",
    "dmc_cheetah_run",
)
SCREENING_SEEDS = (0, 1, 2)
SCREENING_SCHEDULES = (
    abrupt_schedule("mass", 1000, 1.5),
    gradual_schedule("mass", 750, 1250, 1.5),
)
SCREENING_MATRIX = frozenset(
    (task, seed, schedule.name, schedule_digest(schedule))
    for task in SCREENING_TASKS
    for seed in SCREENING_SEEDS
    for schedule in SCREENING_SCHEDULES
)


def _latest_metrics(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    merged: dict[str, Any] = {}
    for line in lines:
        merged.update(json.loads(line))
    return merged


def _oracle_evidence(
    run_dir: Path,
    expected_digest: str,
    schedule_config: dict[str, Any],
    expected_calls: int,
) -> tuple[int, float]:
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
    if not records:
        raise ValueError(f"oracle log missing or ambiguous: {run_dir}")
    calls = [record.get("call") for record in records]
    if calls != list(range(expected_calls)):
        raise ValueError(f"oracle call count mismatch: {run_dir}")
    if any(record.get("schedule_digest") != expected_digest for record in records):
        raise ValueError(f"oracle schedule digest mismatch: {run_dir}")

    schedule = schedule_from_config(schedule_config)
    transitions: list[dict[str, Any]] = []
    for record in records:
        if record.get("reset") is True:
            if record.get("next_step") != len(transitions):
                raise ValueError(f"oracle reset step mismatch: {run_dir}")
            continue
        if record.get("reset") is not False:
            raise ValueError(f"oracle reset marker missing: {run_dir}")
        step = len(transitions)
        expected = schedule.state(step)
        scale = record.get("scale")
        matches = (
            record.get("step") == expected.step
            and record.get("regime_id") == expected.regime_id
            and record.get("factor") == expected.factor
            and record.get("boundary") is expected.boundary
            and isinstance(scale, int | float)
            and math.isclose(float(scale), expected.scale, rel_tol=1e-12)
        )
        if not matches:
            raise ValueError(f"oracle state mismatch at step {step}: {run_dir}")
        transitions.append(record)
    if not transitions:
        raise ValueError(f"oracle transition log missing: {run_dir}")
    boundaries = sum(bool(record["boundary"]) for record in transitions)
    return boundaries, float(transitions[-1]["scale"])


def _run_evidence(run_dir: Path) -> dict[str, Any]:
    exit_path = run_dir / "exit_code.txt"
    if not exit_path.is_file() or exit_path.read_text(encoding="utf-8").strip() != "0":
        raise ValueError(f"run did not exit successfully: {run_dir}")
    checkpoint_dir = run_dir / "ckpt"
    if not checkpoint_dir.is_dir() or not any(checkpoint_dir.iterdir()):
        raise ValueError(f"checkpoint missing: {run_dir}")

    identity = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    schedule_config = config.get("schedule")
    expected_digest = config.get("schedule_digest")
    expected_calls = config.get("steps")
    if (
        not isinstance(schedule_config, dict)
        or not isinstance(expected_digest, str)
        or type(expected_calls) is not int
    ):
        raise ValueError(f"shift configuration missing: {run_dir}")
    schedule = schedule_from_config(schedule_config)
    if schedule_digest(schedule) != expected_digest:
        raise ValueError(f"schedule digest mismatch: {run_dir}")

    metrics = _latest_metrics(run_dir / "metrics.jsonl")
    if "episode/score" not in metrics:
        metrics.update(_latest_metrics(run_dir / "scores.jsonl"))
    score = metrics.get("episode/score")
    fps = metrics.get("fps/policy")
    if score is None or fps is None:
        raise ValueError(f"required shift metrics missing: {run_dir}")
    boundaries, final_scale = _oracle_evidence(
        run_dir, expected_digest, schedule_config, expected_calls
    )
    return {
        "task": identity["task"],
        "seed": identity["seed"],
        "schedule": schedule.name,
        "schedule_digest": expected_digest,
        "boundaries": boundaries,
        "final_scale": final_scale,
        "score": score,
        "fps": fps,
    }


def validate_screening_matrix(evidence: list[dict[str, Any]]) -> None:
    combinations = [
        (
            item.get("task"),
            item.get("seed"),
            item.get("schedule"),
            item.get("schedule_digest"),
        )
        for item in evidence
    ]
    if len(combinations) != len(set(combinations)) or set(combinations) != set(
        SCREENING_MATRIX
    ):
        raise ValueError("screening matrix mismatch: missing, extra, or duplicate runs")


def write_shift_gate_report(
    run_dirs: list[Path],
    output: Path,
    *,
    expected_runs: int,
) -> None:
    if len(run_dirs) != expected_runs:
        raise ValueError(
            f"expected {expected_runs} shift runs, found {len(run_dirs)}"
        )
    evidence = [_run_evidence(run_dir) for run_dir in sorted(run_dirs)]
    if expected_runs == len(SCREENING_MATRIX):
        validate_screening_matrix(evidence)
    rows = []
    for item in evidence:
        rows.append(
            f"| {item['task']} | {item['seed']} | "
            f"{item['schedule']} | {item['schedule_digest']} | "
            f"{item['boundaries']} | {item['final_scale']} | "
            f"{item['score']} | {item['fps']} | PASS |"
        )
    text = "\n".join(
        [
            "# Gate 2: Deterministic DMC Shift Benchmark",
            "",
            "| Task | Seed | Schedule | Config | Boundaries | Final scale | "
            "Score | Policy FPS | Status |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
            *rows,
            "",
            "Gate result: PASS",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-runs", type=int, default=18)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_shift_gate_report(
        args.runs,
        args.output,
        expected_runs=args.expected_runs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

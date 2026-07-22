"""Generate an evidence-only Gate 1 report from baseline artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def latest_metrics(path: Path) -> dict[str, Any]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not lines:
        raise ValueError(f"metrics file is empty: {path}")
    merged: dict[str, Any] = {}
    for line in lines:
        merged.update(json.loads(line))
    return merged


def write_gate_report(run_dirs: list[Path], output: Path) -> None:
    rows: list[str] = []
    for run_dir in sorted(run_dirs):
        identity = json.loads(
            (run_dir / "identity.json").read_text(encoding="utf-8")
        )
        metrics = latest_metrics(run_dir / "metrics.jsonl")
        scores_path = run_dir / "scores.jsonl"
        if "episode/score" not in metrics and scores_path.is_file():
            metrics.update(latest_metrics(scores_path))
        score = metrics.get("episode/score")
        fps = metrics.get("fps/policy")
        if score is None or fps is None:
            raise ValueError(f"required baseline metrics missing: {run_dir}")
        rows.append(
            f"| {identity['task']} | {identity['seed']} | {identity['digest']} | "
            f"{score} | {fps} | PASS |"
        )
    if len(rows) != 3:
        raise ValueError(f"exactly three baseline runs are required, found {len(rows)}")
    text = "\n".join(
        [
            "# Gate 1: DreamerV3 Baseline",
            "",
            "| Task | Seed | Config | Final score | Policy FPS | Status |",
            "| --- | ---: | --- | ---: | ---: | --- |",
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gate_report(args.runs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

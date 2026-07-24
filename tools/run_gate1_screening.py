"""Build and execute the reproducible Gate 1 screening matrix."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.schedule import (
    ShiftSchedule,
    abrupt_schedule,
    gradual_schedule,
    schedule_digest,
)
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.experiments.identity import config_digest
from shift_dreamer.router import RouterConfig
from tools.run_detector_shift import detector_config_payload

DEFAULT_TASKS = (
    "dmc_cartpole_swingup",
    "dmc_walker_walk",
    "dmc_cheetah_run",
)
DEFAULT_METHODS = (
    "dreamerv3-shift-benchmark",
    "shift-dreamer-trainable-adapter",
)
DEFAULT_SCHEDULES = ("abrupt", "gradual")
DEFAULT_SEEDS = (0, 1, 2)
FACTOR = "mass"
SCALE = 1.5


def _schedule(kind: str, steps: int) -> ShiftSchedule:
    if kind == "abrupt":
        return abrupt_schedule(FACTOR, steps // 2, SCALE)
    if kind == "gradual":
        return gradual_schedule(FACTOR, steps // 3, 2 * steps // 3, SCALE)
    raise ValueError(f"unsupported schedule kind: {kind}")


def _config(case: dict[str, Any], schedule: ShiftSchedule) -> dict[str, Any]:
    base = {
        "configs": ["dmc_proprio", "debug"],
        "task": case["task"],
        "seed": case["seed"],
        "steps": case["steps"],
        "envs": 1,
        "profile": "cu12",
        "logger_outputs": ["jsonl"],
        "schedule": schedule.to_config(),
        "schedule_digest": schedule_digest(schedule),
    }
    if case["method"] == "dreamerv3-shift-benchmark":
        return {"method": case["method"], **base}
    router = RouterConfig(
        capacity=2,
        top_k=2,
        context_dim=3,
        rank=2,
    )
    return {
        "method": case["method"],
        **base,
        "detector_config": detector_config_payload(DetectorConfig()),
        "router_config": asdict(router),
        "boundary_replay": False,
        "trainable_adapters": True,
        "distributional_latent": False,
    }


def build_gate1_cases(
    steps: int = 500,
    tasks: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    schedule_kinds: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
) -> list[dict[str, Any]]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    tasks = tuple(DEFAULT_TASKS if tasks is None else tasks)
    methods = tuple(DEFAULT_METHODS if methods is None else methods)
    schedule_kinds = tuple(
        DEFAULT_SCHEDULES if schedule_kinds is None else schedule_kinds
    )
    seeds = tuple(DEFAULT_SEEDS if seeds is None else seeds)
    unknown_tasks = set(tasks) - set(DEFAULT_TASKS)
    if unknown_tasks:
        raise ValueError(f"unsupported task: {sorted(unknown_tasks)}")
    unknown_methods = set(methods) - set(DEFAULT_METHODS)
    if unknown_methods:
        raise ValueError(f"unsupported method: {sorted(unknown_methods)}")
    unknown_schedules = set(schedule_kinds) - set(DEFAULT_SCHEDULES)
    if unknown_schedules:
        raise ValueError(f"unsupported schedule kind: {sorted(unknown_schedules)}")
    cases: list[dict[str, Any]] = []
    for task in tasks:
        for method in methods:
            for schedule_kind in schedule_kinds:
                schedule = _schedule(schedule_kind, steps)
                for seed in seeds:
                    case = {
                        "case_id": (
                            f"{method}__{task}__{schedule_kind}__s{seed}"
                        ),
                        "method": method,
                        "task": task,
                        "seed": int(seed),
                        "steps": steps,
                        "schedule_kind": schedule_kind,
                        "factor": FACTOR,
                        "scale": SCALE,
                        "config_digest": config_digest(
                            _config(
                                {
                                    "method": method,
                                    "task": task,
                                    "seed": int(seed),
                                    "steps": steps,
                                },
                                schedule,
                            )
                        ),
                    }
                    cases.append(case)
    return cases


def write_manifest(cases: list[dict[str, Any]], output: Path) -> None:
    if not cases:
        raise ValueError("matrix is empty")
    steps = {case["steps"] for case in cases}
    if len(steps) != 1:
        raise ValueError("matrix must use one step budget")
    payload = {
        "schema_version": 1,
        "steps": next(iter(steps)),
        "case_count": len(cases),
        "cases": cases,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def merge_existing_results(cases: list[dict[str, Any]], manifest: Path) -> None:
    if not manifest.is_file():
        return
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    previous = {
        case["case_id"]: case
        for case in payload.get("cases", [])
        if isinstance(case, dict) and "case_id" in case
    }
    for case in cases:
        old = previous.get(case["case_id"])
        if old is None or old.get("config_digest") != case.get("config_digest"):
            continue
        for key in ("run_dir", "returncode"):
            if key in old:
                case[key] = old[key]


def _execute_case(
    case: dict[str, Any], upstream: Path, output_root: Path
) -> tuple[int, Path]:
    schedule = _schedule(case["schedule_kind"], case["steps"])
    if case["method"] == "dreamerv3-shift-benchmark":
        from tools.run_shift_baseline import run_shift_baseline

        return run_shift_baseline(
            upstream, output_root / "baseline", case["task"], case["seed"],
            case["steps"], schedule
        )
    from tools.run_detector_shift import run_detector_shift

    return run_detector_shift(
        upstream,
        output_root / "shift",
        case["task"],
        case["seed"],
        case["steps"],
        schedule,
        DetectorConfig(),
        router_config=RouterConfig(capacity=2, top_k=2, context_dim=3, rank=2),
        trainable_adapters=True,
    )


def _validate_run(run_dir: Path) -> None:
    if (run_dir / "exit_code.txt").read_text(encoding="utf-8").strip() != "0":
        raise RuntimeError(f"run failed: {run_dir}")
    if not any((run_dir / "ckpt").rglob("agent.pkl")):
        raise RuntimeError(f"checkpoint missing: {run_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/gate1"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("docs/gates/gate-01-screening-manifest.json"),
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--index", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cases = build_gate1_cases(steps=args.steps)
    merge_existing_results(cases, args.manifest)
    write_manifest(cases, args.manifest)
    if args.dry_run or (args.index is None and not args.all):
        print(args.manifest)
        return 0
    indices = range(len(cases)) if args.all else (args.index,)
    for index in indices:
        if index is None or index < 0 or index >= len(cases):
            parser.error("case index is outside the matrix")
        returncode, run_dir = _execute_case(
            cases[index], args.upstream, args.output_root
        )
        _validate_run(run_dir)
        cases[index]["run_dir"] = str(run_dir)
        cases[index]["returncode"] = returncode
        write_manifest(cases, args.manifest)
        print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run DreamerV3 against a deterministic DMC dynamics-shift schedule."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.schedule import (
    ShiftSchedule,
    abrupt_schedule,
    gradual_schedule,
    recurring_schedule,
    schedule_digest,
)
from shift_dreamer.experiments.identity import RunIdentity, config_digest, reserve_run
from shift_dreamer.upstream import require_verified_upstream


def shift_baseline_config(
    task: str,
    seed: int,
    steps: int,
    schedule: ShiftSchedule,
) -> dict[str, Any]:
    return {
        "method": "dreamerv3-shift-benchmark",
        "configs": ["dmc_proprio", "debug"],
        "task": task,
        "seed": seed,
        "steps": steps,
        "envs": 1,
        "profile": "cu12",
        "logger_outputs": ["jsonl"],
        "schedule": schedule.to_config(),
        "schedule_digest": schedule_digest(schedule),
    }


def run_shift_baseline(
    upstream: Path,
    output_root: Path,
    task: str,
    seed: int,
    steps: int,
    schedule: ShiftSchedule,
) -> tuple[int, Path]:
    require_verified_upstream(upstream)
    config = shift_baseline_config(task, seed, steps, schedule)
    identity = RunIdentity(
        "dreamerv3-shift-benchmark",
        task,
        seed,
        config_digest(config),
    )
    run_dir = reserve_run(output_root, identity, config)
    schedule_path = run_dir / "schedule.json"
    schedule_path.write_text(
        json.dumps(schedule.to_config(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        "-m",
        "shift_dreamer.benchmark.entrypoint",
        "--upstream",
        str(upstream.resolve()),
        "--schedule",
        str(schedule_path.resolve()),
        "--run-dir",
        str(run_dir.resolve()),
        "--",
        "--configs",
        "dmc_proprio",
        "debug",
        "--task",
        task,
        "--seed",
        str(seed),
        "--run.steps",
        str(steps),
        "--run.envs",
        "1",
        "--logdir",
        str(run_dir.resolve()),
        "--jax.platform",
        "cuda",
        "--logger.outputs",
        "jsonl",
    ]
    environment = os.environ.copy()
    environment.setdefault("MUJOCO_GL", "egl")
    result = subprocess.run(command, check=False, env=environment)
    (run_dir / "exit_code.txt").write_text(
        f"{result.returncode}\n", encoding="utf-8"
    )
    return result.returncode, run_dir


def _schedule_from_args(args: argparse.Namespace) -> ShiftSchedule:
    if args.schedule_kind == "abrupt":
        return abrupt_schedule(args.factor, args.shift_step, args.scale)
    if args.schedule_kind == "gradual":
        return gradual_schedule(
            args.factor, args.start_step, args.end_step, args.scale
        )
    return recurring_schedule(
        args.factor, args.first_step, args.second_step, args.scale
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/shift_baselines")
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--schedule-kind",
        choices=("abrupt", "gradual", "recurring"),
        required=True,
    )
    parser.add_argument(
        "--factor",
        choices=("mass", "friction", "gravity", "actuator_gain"),
        default="mass",
    )
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--shift-step", type=int, default=1000)
    parser.add_argument("--start-step", type=int, default=750)
    parser.add_argument("--end-step", type=int, default=1250)
    parser.add_argument("--first-step", type=int, default=500)
    parser.add_argument("--second-step", type=int, default=1000)
    args = parser.parse_args()
    returncode, run_dir = run_shift_baseline(
        args.upstream,
        args.output_root,
        args.task,
        args.seed,
        args.steps,
        _schedule_from_args(args),
    )
    print(run_dir)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())

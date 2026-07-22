"""Run an immutable DreamerV3 baseline with an identity-aware output directory."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

from shift_dreamer.experiments.identity import RunIdentity, config_digest, reserve_run
from shift_dreamer.upstream import build_upstream_command, require_verified_upstream


def baseline_config(task: str, seed: int, steps: int) -> dict[str, Any]:
    return {
        "method": "dreamerv3",
        "configs": ["dmc_proprio", "debug"],
        "task": task,
        "seed": seed,
        "steps": steps,
        "envs": 1,
        "profile": "cu12",
        "logger_outputs": ["jsonl"],
    }


def run_baseline(
    upstream: Path,
    output_root: Path,
    task: str,
    seed: int,
    steps: int,
) -> tuple[int, Path]:
    require_verified_upstream(upstream)
    config = baseline_config(task, seed, steps)
    identity = RunIdentity("dreamerv3", task, seed, config_digest(config))
    run_dir = reserve_run(output_root, identity, config)
    arguments = [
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
        str(run_dir),
        "--jax.platform",
        "cuda",
        "--logger.outputs",
        "jsonl",
    ]
    result = subprocess.run(build_upstream_command(upstream, arguments), check=False)
    (run_dir / "exit_code.txt").write_text(
        f"{result.returncode}\n", encoding="utf-8"
    )
    return result.returncode, run_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/baselines")
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    returncode, run_dir = run_baseline(
        args.upstream,
        args.output_root,
        args.task,
        args.seed,
        args.steps,
    )
    print(run_dir)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())

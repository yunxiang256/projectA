"""Run a stationary pretrain followed by checkpointed shift evaluation."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.schedule import (
    ShiftSchedule,
    abrupt_schedule,
    gradual_schedule,
    recurring_schedule,
)
from shift_dreamer.detector import DetectorConfig

try:
    from tools.run_detector_shift import run_detector_shift
    from tools.run_shift_baseline import run_shift_baseline
except ModuleNotFoundError:
    from run_detector_shift import run_detector_shift
    from run_shift_baseline import run_shift_baseline


def resolve_checkpoint_dir(path: Path) -> Path:
    """Resolve an elements checkpoint directory or its latest pointer."""
    path = path.resolve()
    if path.is_dir():
        return path
    if not path.is_file():
        raise ValueError(f"checkpoint path is missing: {path}")
    target = path.read_text(encoding="utf-8").strip()
    if not target:
        raise ValueError(f"checkpoint pointer is empty: {path}")
    candidate = (path.parent / target).resolve()
    if candidate.parent != path.parent.resolve() or not candidate.is_dir():
        raise ValueError(f"checkpoint pointer target is invalid: {path}")
    return candidate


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


def _validate_eval_window(eval_steps: int, schedule: ShiftSchedule) -> None:
    if eval_steps <= 0:
        raise ValueError("eval_steps must be positive")
    if not any(
        0 < segment.start_step < eval_steps
        for segment in schedule.segments
    ):
        raise ValueError("evaluation schedule has no boundary before eval_steps")


def _read_detector_config(path: Path | None) -> DetectorConfig:
    if path is None:
        return DetectorConfig()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("detector config must be an object")
    return DetectorConfig(**raw)


def run_checkpointed_detector(
    upstream: Path,
    output_root: Path,
    task: str,
    seed: int,
    pretrain_steps: int,
    eval_steps: int,
    schedule: ShiftSchedule,
    detector_config: DetectorConfig,
) -> tuple[int, Path, Path]:
    """Pretrain on a stationary environment, then evaluate from that checkpoint."""
    if pretrain_steps <= 0:
        raise ValueError("pretrain_steps must be positive")
    _validate_eval_window(eval_steps, schedule)
    output_root = output_root.resolve()
    stationary = abrupt_schedule(
        schedule.segments[0].factor, pretrain_steps + 1, 1.0
    )
    pretrain_rc, pretrain_dir = run_shift_baseline(
        upstream,
        output_root / "pretrain",
        task,
        seed,
        pretrain_steps,
        stationary,
    )
    if pretrain_rc != 0:
        return pretrain_rc, pretrain_dir, output_root / "eval"
    checkpoint = resolve_checkpoint_dir(pretrain_dir / "ckpt" / "latest")
    eval_rc, eval_dir = run_detector_shift(
        upstream,
        output_root / "eval",
        task,
        seed,
        eval_steps,
        schedule,
        detector_config,
        script="eval_only",
        from_checkpoint=checkpoint,
    )
    protocol: dict[str, Any] = {
        "version": 1,
        "task": task,
        "seed": seed,
        "pretrain_steps": pretrain_steps,
        "eval_steps": eval_steps,
        "stationary_schedule": stationary.to_config(),
        "evaluation_schedule": schedule.to_config(),
        "pretrain_run": str(pretrain_dir),
        "checkpoint": str(checkpoint),
        "evaluation_run": str(eval_dir),
        "detector_config": asdict(detector_config),
        "pretrain_exit_code": pretrain_rc,
        "evaluation_exit_code": eval_rc,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return eval_rc, pretrain_dir, eval_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/checkpointed_detector")
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pretrain-steps", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=10000)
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
    parser.add_argument("--shift-step", type=int, default=7000)
    parser.add_argument("--start-step", type=int, default=6000)
    parser.add_argument("--end-step", type=int, default=8000)
    parser.add_argument("--first-step", type=int, default=5000)
    parser.add_argument("--second-step", type=int, default=7000)
    parser.add_argument("--detector-config", type=Path)
    args = parser.parse_args()
    config = _read_detector_config(args.detector_config)
    code, pretrain_dir, eval_dir = run_checkpointed_detector(
        args.upstream,
        args.output_root,
        args.task,
        args.seed,
        args.pretrain_steps,
        args.steps,
        _schedule_from_args(args),
        config,
    )
    print(pretrain_dir)
    print(eval_dir)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

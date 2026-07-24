"""Run an opt-in online residual detector against a deterministic shift."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.entrypoint import shift_sensitive_config_from_file
from shift_dreamer.benchmark.schedule import (
    ShiftSchedule,
    abrupt_schedule,
    gradual_schedule,
    recurring_schedule,
    schedule_digest,
)
from shift_dreamer.detector import LEGACY_CONFIG_FIELDS, DetectorConfig
from shift_dreamer.experiments.identity import RunIdentity, config_digest, reserve_run
from shift_dreamer.router import RouterConfig
from shift_dreamer.shadow_reference import ShadowConfig
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from shift_dreamer.upstream import require_verified_upstream


def detector_config_payload(config: DetectorConfig) -> dict[str, object]:
    """Serialize the legacy schema unless the slow path is explicitly enabled."""
    raw = asdict(config)
    if not config.slow_enabled:
        return {field: raw[field] for field in LEGACY_CONFIG_FIELDS}
    return raw


def detector_shift_config(
    task: str,
    seed: int,
    steps: int,
    schedule: ShiftSchedule,
    detector_config: DetectorConfig,
    router_config: RouterConfig | None = None,
    boundary_replay: bool = False,
    trainable_adapters: bool = False,
    shadow_config: ShadowConfig | None = None,
    script: str = "train",
    from_checkpoint: Path | None = None,
    distributional_latent_artifact_dir: Path | None = None,
    shift_sensitive_config: ShiftSensitiveConfig | None = None,
) -> dict[str, Any]:
    if script not in {"train", "eval_only"}:
        raise ValueError(f"unsupported run script: {script}")
    if script == "eval_only" and from_checkpoint is None:
        raise ValueError("eval_only requires from_checkpoint")
    if router_config is not None:
        if trainable_adapters:
            method = (
                "shift-dreamer-trainable-adapter-replay"
                if boundary_replay
                else "shift-dreamer-trainable-adapter"
            )
        else:
            method = (
                "shift-dreamer-adapter-replay"
                if boundary_replay
                else "shift-dreamer-adapter"
            )
    elif boundary_replay:
        method = "dreamerv3-detector-replay"
    else:
        method = "dreamerv3-online-detector"
    if shadow_config is not None:
        method = method.replace(
            "dreamerv3-online-detector", "dreamerv3-shadow-detector"
        )
    config = {
        "method": method,
        "configs": ["dmc_proprio", "debug"],
        "task": task,
        "seed": seed,
        "steps": steps,
        "envs": 1,
        "profile": "cu12",
        "logger_outputs": ["jsonl"],
        "schedule": schedule.to_config(),
        "schedule_digest": schedule_digest(schedule),
        "detector_config": detector_config_payload(detector_config),
        "router_config": asdict(router_config) if router_config is not None else None,
        "boundary_replay": boundary_replay,
        "trainable_adapters": trainable_adapters,
    }
    if shadow_config is not None:
        config["shadow_config"] = asdict(shadow_config)
    config["distributional_latent"] = (
        distributional_latent_artifact_dir is not None
    )
    if shift_sensitive_config is not None:
        config["shift_sensitive_config"] = asdict(shift_sensitive_config)
    if script != "train":
        config["script"] = script
    if from_checkpoint is not None:
        config["from_checkpoint"] = str(from_checkpoint)
    return config


def run_detector_shift(
    upstream: Path,
    output_root: Path,
    task: str,
    seed: int,
    steps: int,
    schedule: ShiftSchedule,
    detector_config: DetectorConfig,
    router_config: RouterConfig | None = None,
    boundary_replay: bool = False,
    trainable_adapters: bool = False,
    shadow_config: ShadowConfig | None = None,
    script: str = "train",
    from_checkpoint: Path | None = None,
    latent_artifact_dir: Path | None = None,
    distributional_latent_artifact_dir: Path | None = None,
    shift_sensitive_config: ShiftSensitiveConfig | None = None,
) -> tuple[int, Path]:
    require_verified_upstream(upstream)
    config = detector_shift_config(
        task,
        seed,
        steps,
        schedule,
        detector_config,
        router_config,
        boundary_replay,
        trainable_adapters,
        shadow_config,
        script,
        from_checkpoint,
        distributional_latent_artifact_dir,
        shift_sensitive_config,
    )
    identity = RunIdentity(
        str(config["method"]),
        task,
        seed,
        config_digest(config),
    )
    run_dir = reserve_run(output_root, identity, config)
    schedule_path = run_dir / "schedule.json"
    detector_path = run_dir / "detector_config.json"
    schedule_path.write_text(
        json.dumps(schedule.to_config(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    detector_path.write_text(
        json.dumps(detector_config_payload(detector_config), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    shift_sensitive_path = run_dir / "shift_sensitive_config.json"
    if shift_sensitive_config is not None:
        shift_sensitive_path.write_text(
            json.dumps(asdict(shift_sensitive_config), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    shadow_path = run_dir / "shadow_config.json"
    if shadow_config is not None:
        shadow_path.write_text(
            json.dumps(asdict(shadow_config), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    adapter_path = run_dir / "adapter_config.json"
    if router_config is not None:
        adapter_path.write_text(
            json.dumps(asdict(router_config), indent=2, sort_keys=True) + "\n",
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
        "--detector-config",
        str(detector_path.resolve()),
    ]
    if shadow_config is not None:
        command.extend(["--shadow-config", str(shadow_path.resolve())])
    if shift_sensitive_config is not None:
        command.extend(
            ["--shift-sensitive-config", str(shift_sensitive_path.resolve())]
        )
    if router_config is not None:
        command.extend(["--adapter-config", str(adapter_path.resolve())])
    if trainable_adapters:
        command.append("--trainable-adapters")
    if boundary_replay:
        command.append("--boundary-replay")
    if latent_artifact_dir is not None:
        command.extend(["--latent-artifact-dir", str(latent_artifact_dir.resolve())])
    if distributional_latent_artifact_dir is not None:
        command.extend(
            [
                "--distributional-latent-artifact-dir",
                str(distributional_latent_artifact_dir.resolve()),
            ]
        )
    command.extend(
        [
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
    )
    if script != "train":
        command.extend(["--script", script])
    if from_checkpoint is not None:
        command.extend(["--run.from_checkpoint", str(from_checkpoint.resolve())])
    environment = os.environ.copy()
    environment.setdefault("MUJOCO_GL", "egl")
    result = subprocess.run(command, check=False, env=environment)
    (run_dir / "exit_code.txt").write_text(f"{result.returncode}\n", encoding="utf-8")
    return result.returncode, run_dir


def _schedule_from_args(args: argparse.Namespace) -> ShiftSchedule:
    if args.schedule_kind == "abrupt":
        return abrupt_schedule(args.factor, args.shift_step, args.scale)
    if args.schedule_kind == "gradual":
        return gradual_schedule(args.factor, args.start_step, args.end_step, args.scale)
    return recurring_schedule(
        args.factor, args.first_step, args.second_step, args.scale
    )


def main() -> int:
    defaults = DetectorConfig()
    adapter_defaults = RouterConfig(context_dim=3)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/detector_runs")
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--script", choices=("train", "eval_only"), default="train")
    parser.add_argument("--from-checkpoint", type=Path)
    parser.add_argument("--latent-artifact-dir", type=Path)
    parser.add_argument("--distributional-latent-artifact-dir", type=Path)
    parser.add_argument("--shift-sensitive-config", type=Path)
    parser.add_argument(
        "--schedule-kind", choices=("abrupt", "gradual", "recurring"), required=True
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
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--drift", type=float, default=defaults.drift)
    parser.add_argument("--min-dwell", type=int, default=defaults.min_dwell)
    parser.add_argument("--cooldown", type=int, default=defaults.cooldown)
    parser.add_argument("--hysteresis", type=float, default=defaults.hysteresis)
    parser.add_argument("--min-zscore", type=float, default=defaults.min_zscore)
    parser.add_argument("--persistence", type=int, default=defaults.persistence)
    parser.add_argument("--two-sided", action="store_true")
    parser.add_argument("--slow-enabled", action="store_true")
    parser.add_argument("--slow-window", type=int, default=defaults.slow_window)
    parser.add_argument("--slow-threshold", type=float, default=defaults.slow_threshold)
    parser.add_argument("--slow-drift", type=float, default=defaults.slow_drift)
    parser.add_argument(
        "--slow-min-zscore", type=float, default=defaults.slow_min_zscore
    )
    parser.add_argument(
        "--slow-persistence", type=int, default=defaults.slow_persistence
    )
    parser.add_argument("--enable-shadow", action="store_true")
    parser.add_argument("--shadow-sync-interval", type=int, default=1000)
    parser.add_argument("--shadow-freeze-probability", type=float, default=0.25)
    parser.add_argument("--shadow-rebaseline-dwell", type=int, default=1000)
    parser.add_argument("--shadow-epsilon", type=float, default=1e-6)
    parser.add_argument("--enable-adapters", action="store_true")
    parser.add_argument("--trainable-adapters", action="store_true")
    parser.add_argument(
        "--adapter-capacity", type=int, default=adapter_defaults.capacity
    )
    parser.add_argument("--adapter-top-k", type=int, default=adapter_defaults.top_k)
    parser.add_argument("--adapter-rank", type=int, default=adapter_defaults.rank)
    parser.add_argument(
        "--adapter-novelty-threshold",
        type=float,
        default=adapter_defaults.novelty_threshold,
    )
    parser.add_argument(
        "--adapter-temperature", type=float, default=adapter_defaults.temperature
    )
    parser.add_argument("--boundary-replay", action="store_true")
    args = parser.parse_args()
    shift_sensitive_config = (
        shift_sensitive_config_from_file(args.shift_sensitive_config.resolve())
        if args.shift_sensitive_config is not None
        else None
    )
    detector_config = DetectorConfig(
        warmup_steps=args.warmup_steps,
        threshold=args.threshold,
        drift=args.drift,
        min_dwell=args.min_dwell,
        cooldown=args.cooldown,
        hysteresis=args.hysteresis,
        min_zscore=args.min_zscore,
        persistence=args.persistence,
        two_sided=args.two_sided,
        slow_enabled=args.slow_enabled,
        slow_window=args.slow_window,
        slow_threshold=args.slow_threshold,
        slow_drift=args.slow_drift,
        slow_min_zscore=args.slow_min_zscore,
        slow_persistence=args.slow_persistence,
    )
    shadow_config = ShadowConfig(
        enabled=True,
        sync_interval=args.shadow_sync_interval,
        freeze_probability=args.shadow_freeze_probability,
        rebaseline_dwell=args.shadow_rebaseline_dwell,
        epsilon=args.shadow_epsilon,
    )
    if args.adapter_top_k > 2:
        parser.error("runtime adapter top_k must be at most two")
    if args.trainable_adapters and not args.enable_adapters:
        parser.error("trainable adapters require --enable-adapters")
    router_config = (
        RouterConfig(
            capacity=args.adapter_capacity,
            top_k=args.adapter_top_k,
            context_dim=3,
            rank=args.adapter_rank,
            novelty_threshold=args.adapter_novelty_threshold,
            temperature=args.adapter_temperature,
        )
        if args.enable_adapters
        else None
    )
    returncode, run_dir = run_detector_shift(
        args.upstream,
        args.output_root,
        args.task,
        args.seed,
        args.steps,
        _schedule_from_args(args),
        detector_config,
        router_config=router_config,
        boundary_replay=args.boundary_replay,
        trainable_adapters=args.trainable_adapters,
        shadow_config=shadow_config if args.enable_shadow else None,
        script=args.script,
        from_checkpoint=args.from_checkpoint,
        latent_artifact_dir=args.latent_artifact_dir,
        distributional_latent_artifact_dir=args.distributional_latent_artifact_dir,
        shift_sensitive_config=shift_sensitive_config,
    )
    print(run_dir)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())

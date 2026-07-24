"""Run the gated PhysicsAnchor representation pilot on Cartpole."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.schedule import abrupt_schedule
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.distributional_latent import load_distributional_records
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from shift_dreamer.upstream import require_verified_upstream
from tools.evaluate_distributional_latent import (
    DistributionalLatentEvalConfig,
    evaluate_distributional_latent,
)
from tools.run_detector_shift import run_detector_shift


def _split_stationary(source: Path, root: Path) -> tuple[Path, Path]:
    records = list(load_distributional_records(source))
    if len(records) < 200:
        raise ValueError("stationary pilot artifact must contain 200 records")
    root.mkdir(parents=True, exist_ok=True)
    train = root / "train.jsonl"
    calibration = root / "calibration.jsonl"
    for target, subset in ((train, records[:100]), (calibration, records[100:200])):
        target.write_text(
            "\n".join(
                json.dumps(
                    {
                        "schema_version": record.schema_version,
                        "step": record.step,
                        "reset": False,
                        "posterior_deter": list(record.posterior_deter),
                        "action": list(record.action),
                        "prior_deter_next": list(record.prior_deter_next),
                        "posterior_deter_next": list(record.posterior_deter_next),
                        "prior_logits_next": [
                            list(row) for row in record.prior_logits_next
                        ],
                        "posterior_logits_next": [
                            list(row) for row in record.posterior_logits_next
                        ],
                        **(
                            {"physics_error": record.physics_error}
                            if record.physics_error is not None
                            else {}
                        ),
                    }
                )
                for record in subset
            )
            + "\n",
            encoding="utf-8",
        )
    return train, calibration


def run_pilot(
    upstream: Path,
    output: Path,
    seeds: tuple[int, ...] = (0, 1, 2),
    pretrain_steps: int = 5000,
    eval_steps: int = 1000,
    shift_step: int = 300,
) -> dict[str, object]:
    require_verified_upstream(upstream)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
    output.mkdir(parents=True, exist_ok=True)
    detector_config = DetectorConfig(
        warmup_steps=0,
        threshold=6.0,
        drift=0.5,
        min_dwell=20,
        cooldown=100,
        min_zscore=0.0,
        persistence=1,
    )
    shift_config = ShiftSensitiveConfig(
        enabled=True,
        transition_weight=0.1,
        delta_weight=0.05,
        physics_weight=0.2,
        multi_step_weight=0.1,
        horizons=(1, 3),
    )
    evaluator_config = DistributionalLatentEvalConfig(
        knn_k=3,
        calibration_quantile=0.999,
        persistence=2,
        cusum_drift=0.1,
        cusum_threshold=1.0,
    )
    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        seed_root = output / f"seed{seed}"
        pretrain_code, pretrain_run = run_detector_shift(
            upstream,
            seed_root / "pretrain",
            "dmc_cartpole_swingup",
            seed,
            pretrain_steps,
            abrupt_schedule("mass", 1_000_000, 1.5),
            detector_config,
            script="train",
            shift_sensitive_config=shift_config,
        )
        latest = pretrain_run / "ckpt" / "latest"
        checkpoint = latest.parent / latest.read_text(encoding="utf-8").strip()
        stationary_artifacts = seed_root / "latent_stationary"
        shift_artifacts = seed_root / "latent_shift"
        stationary_code, stationary_run = run_detector_shift(
            upstream,
            seed_root / "stationary",
            "dmc_cartpole_swingup",
            seed,
            eval_steps,
            abrupt_schedule("mass", 1_000_000, 1.5),
            detector_config,
            script="eval_only",
            from_checkpoint=checkpoint,
            distributional_latent_artifact_dir=stationary_artifacts,
            shift_sensitive_config=shift_config,
        )
        shift_code, shift_run = run_detector_shift(
            upstream,
            seed_root / "shift",
            "dmc_cartpole_swingup",
            seed,
            eval_steps,
            abrupt_schedule("mass", shift_step, 3.0),
            detector_config,
            script="eval_only",
            from_checkpoint=checkpoint,
            distributional_latent_artifact_dir=shift_artifacts,
            shift_sensitive_config=shift_config,
        )
        stationary_file = next(stationary_artifacts.glob("*.jsonl"))
        shift_file = next(shift_artifacts.glob("*.jsonl"))
        train, calibration = _split_stationary(stationary_file, seed_root / "split")
        shift_report = evaluate_distributional_latent(
            train, calibration, shift_file, shift_step, evaluator_config
        )
        control_report = evaluate_distributional_latent(
            train, calibration, stationary_file, None, evaluator_config
        )
        seed_reports.append(
            {
                "seed": seed,
                "pretrain_exit_code": pretrain_code,
                "stationary_exit_code": stationary_code,
                "shift_exit_code": shift_code,
                "pretrain_run": str(pretrain_run),
                "stationary_run": str(stationary_run),
                "shift_run": str(shift_run),
                "shift": shift_report,
                "stationary_control": control_report,
            }
        )
    passes = bool(seed_reports) and all(
        item["pretrain_exit_code"] == 0
        and item["stationary_exit_code"] == 0
        and item["shift_exit_code"] == 0
        and item["shift"]["passes_latent_gate"]
        and item["stationary_control"]["passes_latent_gate"]
        for item in seed_reports
    )
    report = {
        "protocol": {
            "seeds": list(seeds),
            "pretrain_steps": pretrain_steps,
            "eval_steps": eval_steps,
            "shift_step": shift_step,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "shift_sensitive_config": {
                "enabled": True,
                "physics_weight": 0.2,
                "horizons": [1, 3],
            },
        },
        "seed_reports": seed_reports,
        "passes_latent_gate": passes,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--pretrain-steps", type=int, default=5000)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--shift-step", type=int, default=300)
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    report = run_pilot(
        args.upstream,
        args.output,
        seeds,
        args.pretrain_steps,
        args.eval_steps,
        args.shift_step,
    )
    return 0 if report["passes_latent_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

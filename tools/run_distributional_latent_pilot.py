"""Run a small frozen-checkpoint distributional latent representation pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from shift_dreamer.benchmark.schedule import abrupt_schedule
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.distributional_latent import load_distributional_records
from shift_dreamer.upstream import require_verified_upstream
from tools.evaluate_distributional_latent import (
    DistributionalLatentEvalConfig,
    evaluate_distributional_latent,
)
from tools.run_detector_shift import run_detector_shift


def _detector_config() -> DetectorConfig:
    return DetectorConfig(
        warmup_steps=0,
        threshold=6.0,
        drift=0.5,
        min_dwell=20,
        cooldown=100,
        min_zscore=0.0,
        persistence=1,
    )


def _split_artifact(source: Path, train: Path, calibration: Path) -> None:
    records = list(load_distributional_records(source))
    if len(records) < 200:
        raise ValueError("pilot stationary artifact must contain at least 200 records")
    train.parent.mkdir(parents=True, exist_ok=True)
    calibration.parent.mkdir(parents=True, exist_ok=True)
    train.write_text(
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
                }
            )
            for record in records[:100]
        )
        + "\n",
        encoding="utf-8",
    )
    calibration.write_text(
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
                }
            )
            for record in records[100:200]
        )
        + "\n",
        encoding="utf-8",
    )


def run_pilot(
    upstream: Path,
    checkpoint: Path,
    output: Path,
    steps: int = 300,
    shift_step: int = 100,
) -> dict[str, object]:
    require_verified_upstream(upstream)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
    output.mkdir(parents=True, exist_ok=True)
    detector_config = _detector_config()
    stationary_root = output / "stationary"
    shift_root = output / "shift"
    stationary_artifacts = output / "latent_stationary"
    shift_artifacts = output / "latent_shift"
    stationary_code, stationary_run = run_detector_shift(
        upstream,
        stationary_root,
        "dmc_cartpole_swingup",
        2,
        steps,
        abrupt_schedule("mass", 1_000_000, 1.5),
        detector_config,
        script="eval_only",
        from_checkpoint=checkpoint,
        distributional_latent_artifact_dir=stationary_artifacts,
    )
    shift_code, shift_run = run_detector_shift(
        upstream,
        shift_root,
        "dmc_cartpole_swingup",
        2,
        steps,
        abrupt_schedule("mass", shift_step, 3.0),
        detector_config,
        script="eval_only",
        from_checkpoint=checkpoint,
        distributional_latent_artifact_dir=shift_artifacts,
    )
    stationary_file = next(stationary_artifacts.glob("*.jsonl"))
    shift_file = next(shift_artifacts.glob("*.jsonl"))
    train_path = output / "train.jsonl"
    calibration_path = output / "calibration.jsonl"
    _split_artifact(stationary_file, train_path, calibration_path)
    eval_report = evaluate_distributional_latent(
        train_path,
        calibration_path,
        shift_file,
        shift_step,
        DistributionalLatentEvalConfig(
            knn_k=3,
            calibration_quantile=0.999,
            persistence=2,
            cusum_drift=0.1,
            cusum_threshold=1.0,
        ),
    )
    control_report = evaluate_distributional_latent(
        train_path,
        calibration_path,
        stationary_file,
        None,
        DistributionalLatentEvalConfig(
            knn_k=3,
            calibration_quantile=0.999,
            persistence=2,
            cusum_drift=0.1,
            cusum_threshold=1.0,
        ),
    )
    report = {
        "protocol": {
            "steps": steps,
            "shift_step": shift_step,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "checkpoint": str(checkpoint),
        },
        "stationary_exit_code": stationary_code,
        "shift_exit_code": shift_code,
        "stationary_run": str(stationary_run),
        "shift_run": str(shift_run),
        "evaluation": eval_report,
        "stationary_control": control_report,
        "passes_latent_gate": bool(
            stationary_code == 0
            and shift_code == 0
            and eval_report["passes_latent_gate"]
            and control_report["passes_latent_gate"]
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--shift-step", type=int, default=100)
    args = parser.parse_args()
    report = run_pilot(
        args.upstream,
        args.checkpoint,
        args.output,
        args.steps,
        args.shift_step,
    )
    return 0 if report["passes_latent_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

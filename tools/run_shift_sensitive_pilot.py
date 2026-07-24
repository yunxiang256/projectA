"""Run the bounded frozen-checkpoint Shift-Sensitive latent pilot."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shift_dreamer.benchmark.schedule import abrupt_schedule  # noqa: E402
from shift_dreamer.detector import DetectorConfig  # noqa: E402
from shift_dreamer.experiments.identity import config_digest  # noqa: E402
from shift_dreamer.shift_sensitive_transition import (  # noqa: E402
    ShiftSensitiveConfig,
)
from shift_dreamer.upstream import require_verified_upstream  # noqa: E402

try:
    from tools.evaluate_latent_transition import evaluate_latent_transition
    from tools.run_checkpointed_detector import resolve_checkpoint_dir
    from tools.run_detector_shift import run_detector_shift
    from tools.validate_shift_sensitive_checkpoint import (
        validate_checkpoint_artifact,
    )
except ModuleNotFoundError:
    from evaluate_latent_transition import evaluate_latent_transition
    from run_checkpointed_detector import resolve_checkpoint_dir
    from run_detector_shift import run_detector_shift
    from validate_shift_sensitive_checkpoint import validate_checkpoint_artifact

TASK = "dmc_cartpole_swingup"
SEED = 2
PRETRAIN_STEPS = 5000
EVAL_STEPS = 1000
SMOKE_PRETRAIN_STEPS = 1000
SMOKE_EVAL_STEPS = 300
SHIFT_STEP = 100
SHIFT_SCALE = 1.5
DETECTOR_WARMUP_STEPS = 100
DETECTOR_MIN_DWELL = 50
DETECTOR_COOLDOWN = 100


def _write_report(protocol_path: Path, report_path: Path) -> Path:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    lines = [
        "# Shift-Sensitive latent pilot",
        "",
        f"Decision: **{protocol.get('decision', 'NOT_READY')}**",
        "",
        "This bounded smoke protocol is evidence collection only. It is not a",
        "publication claim and cannot promote the latent gate without measured",
        "AUROC, false-alarm, and delay criteria.",
        "",
        f"- Task: {protocol['task']}",
        f"- Seed: {protocol['seed']}",
        f"- Configuration digest: {protocol['config_digest']}",
        f"- Frozen checkpoint: {protocol.get('checkpoint', 'unavailable')}",
        "",
        "## Runs",
        "",
        "| Split | Exit code | Run directory | Latent artifacts |",
        "|---|---:|---|---|",
    ]
    for name, item in protocol["runs"].items():
        lines.append(
            f"| {name} | {item['returncode']} | {item['run_dir']} | "
            f"{item['latent_artifact_dir']} |"
        )
    lines.extend(["", "## Evaluation", ""])
    lines.extend(
        [
            "| Split | AUROC | False alarms / 10k | Delay | Gate |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for name, result in protocol.get("evaluation", {}).items():
        lines.append(
            f"| {name} | {result.get('auroc', 'n/a')} | "
            f"{result.get('false_alarm_rate_per_10k', 'n/a')} | "
            f"{result.get('first_detection_delay', 'n/a')} | "
            f"{result.get('passes_latent_gate', False)} |"
        )
    lines.extend(
        [
            "",
            "The evaluator must be run on disjoint stationary train/calibration",
            "streams and the held-out abrupt mass-shift stream before any gate",
            "decision.",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def write_shift_sensitive_report(
    protocol_path: Path, output_path: Path | None = None
) -> Path:
    """Write a conservative markdown report from the immutable pilot protocol."""
    output_path = output_path or protocol_path.with_name("report.md")
    return _write_report(protocol_path, output_path)


def run_shift_sensitive_pilot(
    upstream: Path,
    output_root: Path,
    config: ShiftSensitiveConfig,
    *,
    pretrain_steps: int = PRETRAIN_STEPS,
    eval_steps: int = EVAL_STEPS,
) -> Path:
    """Run one pretrain and three eval-only exports from one frozen checkpoint."""
    if pretrain_steps <= 0 or eval_steps <= 0:
        raise ValueError("pilot step budgets must be positive")
    if eval_steps <= SHIFT_STEP:
        raise ValueError("shift step must be before the evaluation horizon")
    upstream = upstream.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"pilot identity already exists: {output_root}")
    require_verified_upstream(upstream)
    output_root.mkdir(parents=True, exist_ok=True)

    # Staged evals are short; leave a fixed pre-shift window for calibration.
    detector_config = DetectorConfig(
        warmup_steps=DETECTOR_WARMUP_STEPS,
        min_dwell=DETECTOR_MIN_DWELL,
        cooldown=DETECTOR_COOLDOWN,
    )
    stationary = abrupt_schedule("mass", pretrain_steps + 1, 1.0)
    train_artifact_dir = output_root / "latent" / "train"
    pretrain_code, pretrain_dir = run_detector_shift(
        upstream,
        output_root / "pretrain",
        TASK,
        SEED,
        pretrain_steps,
        stationary,
        detector_config,
        latent_artifact_dir=train_artifact_dir,
        shift_sensitive_config=config,
    )
    if pretrain_code != 0:
        raise RuntimeError(f"pilot pretraining failed with exit code {pretrain_code}")
    checkpoint = resolve_checkpoint_dir(pretrain_dir / "ckpt" / "latest")

    eval_specs = {
        "calibration": abrupt_schedule("mass", eval_steps + 1, 1.0),
        "control": abrupt_schedule("mass", eval_steps + 1, 1.0),
        "mass_shift": abrupt_schedule("mass", SHIFT_STEP, SHIFT_SCALE),
    }
    runs: dict[str, dict[str, object]] = {}
    for name, schedule in eval_specs.items():
        artifact_dir = output_root / "latent" / name
        code, run_dir = run_detector_shift(
            upstream,
            output_root / name,
            TASK,
            SEED,
            eval_steps,
            schedule,
            detector_config,
            script="eval_only",
            from_checkpoint=checkpoint,
            latent_artifact_dir=artifact_dir,
            shift_sensitive_config=config,
        )
        runs[name] = {
            "returncode": code,
            "run_dir": str(run_dir),
            "latent_artifact_dir": str(artifact_dir),
            "checkpoint": str(checkpoint),
        }

    validation: dict[str, dict[str, object]] = {
        "pretrain": validate_checkpoint_artifact(pretrain_dir, train_artifact_dir)
    }
    validation.update(
        {
            name: validate_checkpoint_artifact(
                Path(str(item["run_dir"])), Path(str(item["latent_artifact_dir"]))
            )
            for name, item in runs.items()
        }
    )

    def artifact_file(name: str) -> Path:
        paths = sorted(
            Path(str(runs[name]["latent_artifact_dir"])).glob("*.jsonl")
        )
        if not paths:
            raise ValueError(f"latent artifact file missing for {name}")
        return paths[0]

    train_path = next(iter(sorted(train_artifact_dir.glob("*.jsonl"))), None)
    calibration_path = next(
        iter(sorted((output_root / "latent" / "calibration").glob("*.jsonl"))),
        None,
    )
    if train_path is None or calibration_path is None:
        raise ValueError("train and calibration latent artifacts are required")
    evaluation = {
        "control": evaluate_latent_transition(
            train_path,
            calibration_path,
            artifact_file("control"),
            None,
        ),
        "mass_shift": evaluate_latent_transition(
            train_path,
            calibration_path,
            artifact_file("mass_shift"),
            SHIFT_STEP,
        ),
    }
    decision = (
        "PASS"
        if evaluation and all(
            bool(result.get("passes_latent_gate", False))
            for result in evaluation.values()
        )
        else "NOT_READY"
    )

    protocol_config: dict[str, object] = {
        "version": 2,
        "task": TASK,
        "seed": SEED,
        "pretrain_steps": pretrain_steps,
        "eval_steps": eval_steps,
        "shift_step": SHIFT_STEP,
        "shift_scale": SHIFT_SCALE,
        "upstream": str(upstream),
        "checkpoint": str(checkpoint),
        "shift_sensitive_config": asdict(config),
        "runs": runs,
        "validation": validation,
        "evaluation": evaluation,
        "decision": decision,
    }
    protocol_config["config_digest"] = config_digest(protocol_config)
    protocol_path = output_root / "protocol.json"
    protocol_path.write_text(
        json.dumps(protocol_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return write_shift_sensitive_report(protocol_path)


def run_shift_sensitive_smoke(
    upstream: Path, output_root: Path, config: ShiftSensitiveConfig
) -> Path:
    """Run the bounded 1k/300 V2 protocol with a separate output identity."""
    return run_shift_sensitive_pilot(
        upstream,
        output_root,
        config,
        pretrain_steps=SMOKE_PRETRAIN_STEPS,
        eval_steps=SMOKE_EVAL_STEPS,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/shift-sensitive-pilot")
    )
    parser.add_argument("--shift-sensitive-config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pretrain-steps", type=int)
    parser.add_argument("--eval-steps", type=int)
    args = parser.parse_args()
    if args.shift_sensitive_config is None:
        config = ShiftSensitiveConfig(enabled=True)
    else:
        from shift_dreamer.benchmark.entrypoint import shift_sensitive_config_from_file

        config = shift_sensitive_config_from_file(args.shift_sensitive_config)
    if args.smoke:
        if args.pretrain_steps is not None or args.eval_steps is not None:
            parser.error("--smoke cannot be combined with explicit step budgets")
        report = run_shift_sensitive_smoke(args.upstream, args.output_root, config)
    else:
        report = run_shift_sensitive_pilot(
            args.upstream,
            args.output_root,
            config,
            pretrain_steps=args.pretrain_steps or PRETRAIN_STEPS,
            eval_steps=args.eval_steps or EVAL_STEPS,
        )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

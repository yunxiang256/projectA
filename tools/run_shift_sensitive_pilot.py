"""Run the bounded frozen-checkpoint Shift-Sensitive latent pilot."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from shift_dreamer.benchmark.schedule import abrupt_schedule
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.experiments.identity import config_digest
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from shift_dreamer.upstream import require_verified_upstream
from tools.run_checkpointed_detector import resolve_checkpoint_dir
from tools.run_detector_shift import run_detector_shift

TASK = "dmc_cartpole_swingup"
SEED = 2
PRETRAIN_STEPS = 300
EVAL_STEPS = 300
SHIFT_STEP = 100
SHIFT_SCALE = 1.5


def _write_report(protocol_path: Path, report_path: Path) -> Path:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    lines = [
        "# Shift-Sensitive latent pilot",
        "",
        "Decision: **NOT_READY**",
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
    upstream: Path, output_root: Path, config: ShiftSensitiveConfig
) -> Path:
    """Run one pretrain and three eval-only exports from one frozen checkpoint."""
    upstream = upstream.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"pilot identity already exists: {output_root}")
    require_verified_upstream(upstream)
    output_root.mkdir(parents=True, exist_ok=True)

    detector_config = DetectorConfig()
    stationary = abrupt_schedule("mass", PRETRAIN_STEPS + 1, 1.0)
    pretrain_code, pretrain_dir = run_detector_shift(
        upstream,
        output_root / "pretrain",
        TASK,
        SEED,
        PRETRAIN_STEPS,
        stationary,
        detector_config,
        shift_sensitive_config=config,
    )
    if pretrain_code != 0:
        raise RuntimeError(f"pilot pretraining failed with exit code {pretrain_code}")
    checkpoint = resolve_checkpoint_dir(pretrain_dir / "ckpt" / "latest")

    eval_specs = {
        "calibration": abrupt_schedule("mass", EVAL_STEPS + 1, 1.0),
        "control": abrupt_schedule("mass", EVAL_STEPS + 1, 1.0),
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
            EVAL_STEPS,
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

    protocol_config: dict[str, object] = {
        "version": 1,
        "task": TASK,
        "seed": SEED,
        "pretrain_steps": PRETRAIN_STEPS,
        "eval_steps": EVAL_STEPS,
        "shift_step": SHIFT_STEP,
        "shift_scale": SHIFT_SCALE,
        "upstream": str(upstream),
        "checkpoint": str(checkpoint),
        "shift_sensitive_config": asdict(config),
        "runs": runs,
    }
    protocol_config["config_digest"] = config_digest(protocol_config)
    protocol_path = output_root / "protocol.json"
    protocol_path.write_text(
        json.dumps(protocol_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return write_shift_sensitive_report(protocol_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream", type=Path, default=Path("third_party/dreamerv3_upstream")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/shift-sensitive-pilot")
    )
    parser.add_argument("--shift-sensitive-config", type=Path)
    args = parser.parse_args()
    if args.shift_sensitive_config is None:
        config = ShiftSensitiveConfig(enabled=True)
    else:
        from shift_dreamer.benchmark.entrypoint import shift_sensitive_config_from_file

        config = shift_sensitive_config_from_file(args.shift_sensitive_config)
    report = run_shift_sensitive_pilot(args.upstream, args.output_root, config)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

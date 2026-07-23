"""Generate an evidence-only Gate 6 trainable-adapter report."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REQUIRED_METRICS = {
    "shift_off_max_abs_diff",
    "adapter_gradient_norm",
    "shared_gradient_norm",
    "adapter_parameter_delta",
    "finite_loss",
    "checkpoint_restored",
    "throughput_steps_per_sec",
    "manifest_clean",
    "oracle_free",
}
FORBIDDEN_ORACLE_TERMS = ("oracle", "factor", "scale", "schedule")
REPRO_CONFIG_KEYS = frozenset({"factor", "scale", "schedule"})


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"artifact missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"artifact is not an object: {path}")
    return value


def _reject_oracle(
    data: object, run_dir: Path, allow_repro_config: bool = False
) -> None:
    if allow_repro_config:
        if isinstance(data, dict):
            data = {
                key: value
                for key, value in data.items()
                if key not in REPRO_CONFIG_KEYS
                and not key.startswith("schedule")
            }
        else:
            allow_repro_config = False
    if isinstance(data, dict):
        data = {key: value for key, value in data.items() if key != "oracle_free"}
    encoded = json.dumps(data, sort_keys=True).lower()
    if any(term in encoded for term in FORBIDDEN_ORACLE_TERMS):
        raise ValueError(f"oracle metadata in trainable artifacts: {run_dir}")


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _run_evidence(run_dir: Path) -> dict[str, Any]:
    if (run_dir / "exit_code.txt").read_text(encoding="utf-8").strip() != "0":
        raise ValueError(f"run did not exit successfully: {run_dir}")
    checkpoint = run_dir / "ckpt"
    if not checkpoint.is_dir() or not any(checkpoint.rglob("*")):
        raise ValueError(f"checkpoint missing: {run_dir}")
    identity = _load_json(run_dir / "identity.json")
    config = _load_json(run_dir / "config.json")
    metrics = _load_json(run_dir / "trainable_adapter_metrics.json")
    _reject_oracle(identity, run_dir)
    _reject_oracle(config, run_dir, allow_repro_config=True)
    _reject_oracle(metrics, run_dir)
    if (
        config.get("method") not in {
            "shift-dreamer-trainable-adapter",
            "shift-dreamer-trainable-adapter-replay",
        }
        or identity.get("method") != config.get("method")
        or identity.get("task") != config.get("task")
        or identity.get("seed") != config.get("seed")
        or config.get("trainable_adapters") is not True
        or set(metrics) != REQUIRED_METRICS
    ):
        raise ValueError(f"trainable run identity or schema mismatch: {run_dir}")
    if not _finite_number(metrics["shift_off_max_abs_diff"]):
        raise ValueError(f"parity metric is invalid: {run_dir}")
    if metrics["shift_off_max_abs_diff"] != 0:
        raise ValueError(f"parity metric is nonzero: {run_dir}")
    if not _finite_number(metrics["adapter_gradient_norm"]):
        raise ValueError(f"adapter gradient metric is invalid: {run_dir}")
    if metrics["adapter_gradient_norm"] <= 0:
        raise ValueError(f"adapter gradient is zero: {run_dir}")
    if not _finite_number(metrics["shared_gradient_norm"]):
        raise ValueError(f"shared gradient metric is invalid: {run_dir}")
    if not _finite_number(metrics["adapter_parameter_delta"]):
        raise ValueError(f"adapter parameter metric is invalid: {run_dir}")
    if metrics["adapter_parameter_delta"] <= 0:
        raise ValueError(f"adapter parameter delta is zero: {run_dir}")
    if metrics["finite_loss"] is not True:
        raise ValueError(f"loss is not finite: {run_dir}")
    if metrics["checkpoint_restored"] is not True:
        raise ValueError(f"checkpoint was not restored: {run_dir}")
    if not _finite_number(metrics["throughput_steps_per_sec"]):
        raise ValueError(f"throughput metric is invalid: {run_dir}")
    if metrics["throughput_steps_per_sec"] <= 0:
        raise ValueError(f"throughput metric is non-positive: {run_dir}")
    if metrics["manifest_clean"] is not True:
        raise ValueError(f"upstream manifest is dirty: {run_dir}")
    if metrics["oracle_free"] is not True:
        raise ValueError(f"oracle metadata is present: {run_dir}")
    return {
        "task": identity["task"],
        "seed": identity["seed"],
        **metrics,
    }


def write_trainable_adapter_gate_report(
    run_dirs: list[Path], output: Path
) -> None:
    if not run_dirs:
        raise ValueError("no trainable adapter runs provided")
    evidence = [_run_evidence(path) for path in sorted(run_dirs)]
    rows = [
        f"| {item['task']} | {item['seed']} | "
        f"{item['shift_off_max_abs_diff']} | "
        f"{item['adapter_gradient_norm']} | "
        f"{item['adapter_parameter_delta']} | "
        f"{item['throughput_steps_per_sec']} | PASS |"
        for item in evidence
    ]
    text = "\n".join(
        [
            "# Gate 6: Trainable Adapter Gradient and Parity",
            "",
            "| Task | Seed | SHIFT-off max abs diff | Adapter grad norm | "
            "Adapter parameter delta | Throughput (steps/s) | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            *rows,
            "",
            "Gate 6 result: PASS",
            "",
            "This gate validates optimization and checkpoint contracts. "
            "It does not claim control-performance improvement.",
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
    write_trainable_adapter_gate_report(args.runs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

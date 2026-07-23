import json
from pathlib import Path

import pytest

from tools.write_trainable_adapter_gate_report import (
    write_trainable_adapter_gate_report,
)


def make_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    (run_dir / "ckpt" / "checkpoint-1").mkdir(parents=True)
    (run_dir / "ckpt" / "checkpoint-1" / "agent.pkl").write_bytes(b"state")
    (run_dir / "identity.json").write_text(
        json.dumps({
            "method": "shift-dreamer-trainable-adapter",
            "task": "dmc_cartpole_swingup",
            "seed": 0,
        }), encoding="utf-8"
    )
    (run_dir / "config.json").write_text(
        json.dumps({
            "method": "shift-dreamer-trainable-adapter",
            "task": "dmc_cartpole_swingup",
            "seed": 0,
            "trainable_adapters": True,
            "router_config": {"capacity": 2, "rank": 2},
        }), encoding="utf-8"
    )
    (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
    (run_dir / "trainable_adapter_metrics.json").write_text(
        json.dumps({
            "shift_off_max_abs_diff": 0.0,
            "adapter_gradient_norm": 0.25,
            "shared_gradient_norm": 1.0,
            "adapter_parameter_delta": 0.1,
            "finite_loss": True,
            "checkpoint_restored": True,
            "throughput_steps_per_sec": 10.0,
            "manifest_clean": True,
            "oracle_free": True,
        }), encoding="utf-8"
    )
    return run_dir


def test_trainable_adapter_run_produces_gate_six_report(tmp_path: Path) -> None:
    output = tmp_path / "gate.md"
    write_trainable_adapter_gate_report([make_run(tmp_path)], output)
    text = output.read_text(encoding="utf-8")
    assert "Gate 6" in text
    assert "dmc_cartpole_swingup" in text
    assert "PASS" in text


def test_gate_report_allows_reproducibility_schedule_metadata(
    tmp_path: Path,
) -> None:
    run_dir = make_run(tmp_path)
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["schedule"] = {
        "name": "abrupt-mass-100-1.5",
        "factor": "mass",
        "scale": 1.5,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    write_trainable_adapter_gate_report([run_dir], tmp_path / "gate.md")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("shift_off_max_abs_diff", 1e-6, "parity"),
        ("adapter_gradient_norm", 0.0, "gradient"),
        ("adapter_parameter_delta", 0.0, "parameter"),
        ("finite_loss", False, "loss"),
        ("checkpoint_restored", False, "checkpoint"),
        ("manifest_clean", False, "manifest"),
        ("oracle_free", False, "oracle"),
    ],
)
def test_trainable_adapter_report_rejects_failed_metric(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "trainable_adapter_metrics.json"
    metrics = json.loads(path.read_text())
    metrics[field] = value
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        write_trainable_adapter_gate_report([run_dir], tmp_path / "gate.md")

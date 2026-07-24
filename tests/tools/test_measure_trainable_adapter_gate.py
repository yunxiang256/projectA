import json
from pathlib import Path

from tools.measure_trainable_adapter_gate import (
    measure_trainable_adapter_run,
)


def test_measure_trainable_adapter_run_writes_real_gate_metrics(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "ckpt" / "checkpoint").mkdir(parents=True)
    (run_dir / "ckpt" / "checkpoint" / "agent.pkl").write_bytes(b"state")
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
            "steps": 1,
            "trainable_adapters": True,
            "router_config": {"capacity": 2, "rank": 2},
        }), encoding="utf-8"
    )
    (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
    (run_dir / "resume_verified.txt").write_text("true\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "fps/train": 10.0}) + "\n",
        encoding="utf-8",
    )

    metrics = measure_trainable_adapter_run(run_dir)

    assert metrics["shift_off_max_abs_diff"] == 0.0
    assert metrics["adapter_gradient_norm"] > 0
    assert metrics["adapter_parameter_delta"] > 0
    assert metrics["finite_loss"] is True
    assert metrics["checkpoint_restored"] is True
    assert metrics["throughput_steps_per_sec"] == 10.0

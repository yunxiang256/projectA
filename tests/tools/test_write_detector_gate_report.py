import json
from pathlib import Path

import pytest

from shift_dreamer.benchmark.schedule import abrupt_schedule, schedule_digest
from tools.write_detector_gate_report import write_detector_gate_report


def make_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    schedule = abrupt_schedule("mass", 2, 1.5)
    digest = schedule_digest(schedule)
    config = {
        "method": "dreamerv3-online-detector",
        "task": "dmc_cartpole_swingup",
        "seed": 0,
        "steps": 5,
        "schedule": schedule.to_config(),
        "schedule_digest": digest,
        "detector_config": {
            key: value for key, value in {
                "warmup_steps": 0,
                "threshold": 8.0,
                "drift": 0.5,
                "min_dwell": 50,
                "cooldown": 100,
                "hysteresis": 0.5,
            }.items()
        },
    }
    (run_dir / "identity.json").write_text(
        json.dumps({"method": config["method"], "task": config["task"], "seed": 0}),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
    (run_dir / "ckpt" / "checkpoint-1").mkdir(parents=True)
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"fps/policy": 12.5}) + "\n", encoding="utf-8"
    )
    events = run_dir / "detector"
    events.mkdir()
    event_records = []
    for step in range(4):
        event_records.append(
            {
                "step": step,
                "env_index": 0,
                "residuals": {
                    "dynamics": 0.1,
                    "observation": 0.1,
                    "reward": 0.1,
                },
                "change_probability": 0.0,
                "dominant_channel": "mixed",
                "boundary": False,
                "regime": 0,
                "diagnostics": {
                    "dynamics/z": 0.0,
                    "observation/z": 0.0,
                    "reward/z": 0.0,
                    "dynamics/cusum": 0.0,
                    "observation/cusum": 0.0,
                    "reward/cusum": 0.0,
                    "armed": 1.0,
                    "cooldown_remaining": 0.0,
                },
            }
        )
    (events / "events.jsonl").write_text(
        "\n".join(json.dumps(item) for item in event_records) + "\n",
        encoding="utf-8",
    )
    oracle = run_dir / "oracle"
    oracle.mkdir()
    records = [
        {"call": 0, "reset": True, "next_step": 0, "schedule_digest": digest}
    ]
    for step in range(4):
        state = schedule.state(step)
        records.append(
            {
                "call": step + 1,
                "reset": False,
                "step": step,
                "regime_id": state.regime_id,
                "factor": state.factor,
                "scale": state.scale,
                "boundary": state.boundary,
                "schedule_digest": digest,
            }
        )
    (oracle / "env000-instance001.jsonl").write_text(
        "\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8"
    )
    return run_dir


def test_online_detector_run_produces_gate_row(tmp_path: Path) -> None:
    output = tmp_path / "gate.md"
    write_detector_gate_report([make_run(tmp_path)], output)

    text = output.read_text(encoding="utf-8")
    assert "Gate 4A" in text
    assert "residual_count" in text
    assert "dmc_cartpole_swingup" in text
    assert "PASS" in text


def test_report_rejects_nonfinite_residual(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "detector" / "events.jsonl"
    record = json.loads(path.read_text().splitlines()[0])
    record["residuals"]["dynamics"] = float("nan")
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite detector residual"):
        write_detector_gate_report([run_dir], tmp_path / "gate.md")


def test_report_rejects_oracle_fields_in_detector_events(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "detector" / "events.jsonl"
    record = json.loads(path.read_text().splitlines()[0])
    record["oracle_regime_id"] = 1
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="oracle metadata"):
        write_detector_gate_report([run_dir], tmp_path / "gate.md")


def test_report_rejects_non_monotonic_detector_steps(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "detector" / "events.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[1]["step"] = 0
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="detector steps"):
        write_detector_gate_report([run_dir], tmp_path / "gate.md")

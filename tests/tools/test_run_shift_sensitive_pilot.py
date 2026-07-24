import json
from pathlib import Path

import pytest

from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from tools.run_shift_sensitive_pilot import run_shift_sensitive_pilot


def test_pilot_protocol_uses_one_checkpoint_for_all_eval_runs(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        "tools.run_shift_sensitive_pilot.require_verified_upstream",
        lambda _path: None,
    )

    def fake_run(
        upstream,
        output_root,
        task,
        seed,
        steps,
        schedule,
        detector_config,
        **kwargs,
    ):
        run_dir = output_root / f"run-{len(calls)}"
        run_dir.mkdir(parents=True)
        if kwargs.get("script", "train") == "train":
            checkpoint = run_dir / "ckpt" / "latest"
            checkpoint.mkdir(parents=True)
            (checkpoint / "agent.pkl").write_bytes(b"checkpoint")
        (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
        calls.append(
            {
                "output_root": output_root,
                "task": task,
                "seed": seed,
                "steps": steps,
                "schedule": schedule,
                **kwargs,
            }
        )
        return 0, run_dir

    monkeypatch.setattr("tools.run_shift_sensitive_pilot.run_detector_shift", fake_run)
    config = ShiftSensitiveConfig(enabled=True, hidden_dim=16, rank=4)

    report_path = run_shift_sensitive_pilot(
        tmp_path / "upstream", tmp_path / "out", config
    )

    protocol = json.loads((tmp_path / "out" / "protocol.json").read_text())
    assert report_path.is_file()
    assert protocol["task"] == "dmc_cartpole_swingup"
    assert protocol["seed"] == 2
    assert protocol["shift_sensitive_config"] == {
        "enabled": True,
        "transition_weight": 0.1,
        "delta_weight": 0.05,
        "hidden_dim": 16,
        "rank": 4,
        "physics_weight": 0.2,
        "multi_step_weight": 0.1,
        "horizons": [1, 3],
        "normalization_epsilon": 0.001,
    }
    assert len(calls) == 4
    eval_calls = calls[1:]
    checkpoints = {str(call["from_checkpoint"]) for call in eval_calls}
    assert len(checkpoints) == 1
    assert all(call["script"] == "eval_only" for call in eval_calls)
    assert {call["output_root"].name for call in eval_calls} == {
        "calibration",
        "control",
        "mass_shift",
    }
    assert protocol["config_digest"]


def test_pilot_refuses_existing_protocol_identity(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "out"
    output.mkdir()
    (output / "protocol.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "tools.run_shift_sensitive_pilot.require_verified_upstream",
        lambda _path: None,
    )

    with pytest.raises(FileExistsError, match="pilot identity"):
        run_shift_sensitive_pilot(
            tmp_path / "upstream", output, ShiftSensitiveConfig(enabled=False)
        )


def test_pilot_refuses_modified_upstream(tmp_path: Path, monkeypatch) -> None:
    def reject(_path: Path) -> None:
        raise RuntimeError("upstream verification failed")

    monkeypatch.setattr(
        "tools.run_shift_sensitive_pilot.require_verified_upstream", reject
    )

    with pytest.raises(RuntimeError, match="upstream verification failed"):
        run_shift_sensitive_pilot(
            tmp_path / "upstream",
            tmp_path / "out",
            ShiftSensitiveConfig(enabled=False),
        )

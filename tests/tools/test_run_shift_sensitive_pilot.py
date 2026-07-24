import json
from pathlib import Path

import pytest

import tools.run_shift_sensitive_pilot as pilot
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from tools.run_shift_sensitive_pilot import (
    run_shift_sensitive_pilot,
    run_shift_sensitive_smoke,
)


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
        artifact_dir = kwargs.get("latent_artifact_dir")
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True)
            (artifact_dir / "env000.jsonl").write_text("{}\n", encoding="utf-8")
        (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
        calls.append(
            {
                "output_root": output_root,
                "task": task,
                "seed": seed,
                "steps": steps,
                "schedule": schedule,
                "detector_config": detector_config,
                **kwargs,
            }
        )
        return 0, run_dir

    monkeypatch.setattr("tools.run_shift_sensitive_pilot.run_detector_shift", fake_run)
    monkeypatch.setattr(
        "tools.run_shift_sensitive_pilot.validate_checkpoint_artifact",
        lambda run_dir, artifact_dir: {
            "run_dir": str(run_dir),
            "artifact_dir": str(artifact_dir),
            "record_count": 10,
        },
    )
    monkeypatch.setattr(
        "tools.run_shift_sensitive_pilot.evaluate_latent_transition",
        lambda train, calibration, evaluation, shift_step: {
            "train_count": 10,
            "calibration_count": 10,
            "evaluation_count": 10,
            "shift_step": shift_step,
            "passes_latent_gate": False,
        },
    )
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
    detector_config = calls[0]["detector_config"]
    assert detector_config.warmup_steps == 100
    assert detector_config.min_dwell == 50
    assert detector_config.cooldown == 100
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
    assert protocol["pretrain_steps"] == 5000
    assert protocol["eval_steps"] == 1000
    assert set(protocol["validation"]) == {
        "pretrain",
        "calibration",
        "control",
        "mass_shift",
    }
    assert set(protocol["evaluation"]) == {"control", "mass_shift"}


def test_smoke_uses_short_v2_budget(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_pilot(upstream, output_root, config, *, pretrain_steps, eval_steps):
        captured.update(
            upstream=upstream,
            output_root=output_root,
            config=config,
            pretrain_steps=pretrain_steps,
            eval_steps=eval_steps,
        )
        return tmp_path / "smoke-report.md"

    monkeypatch.setattr(pilot, "run_shift_sensitive_pilot", fake_pilot)
    result = run_shift_sensitive_smoke(
        tmp_path / "upstream", tmp_path / "smoke", ShiftSensitiveConfig(enabled=True)
    )

    assert result.name == "smoke-report.md"
    assert captured["pretrain_steps"] == 1000
    assert captured["eval_steps"] == 300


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

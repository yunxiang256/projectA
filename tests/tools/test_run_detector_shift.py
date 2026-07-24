import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from shift_dreamer.benchmark.schedule import abrupt_schedule, schedule_digest
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.router import RouterConfig
from shift_dreamer.shadow_reference import ShadowConfig
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from tools.run_detector_shift import (
    detector_config_payload,
    detector_shift_config,
    main,
    run_detector_shift,
)


def test_detector_launcher_persists_config_and_enables_entrypoint(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    schedule = abrupt_schedule("mass", 100, 1.5)
    detector_config = DetectorConfig(warmup_steps=20, threshold=6.0)

    returncode, run_dir = run_detector_shift(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        200,
        schedule,
        detector_config,
    )

    config = json.loads((run_dir / "config.json").read_text())
    assert returncode == 0
    assert config["method"] == "dreamerv3-online-detector"
    assert config["schedule_digest"] == schedule_digest(schedule)
    assert "shift_sensitive_config" not in config
    expected_payload = detector_config_payload(detector_config)
    assert config["detector_config"] == expected_payload
    assert (
        json.loads((run_dir / "detector_config.json").read_text())
        == expected_payload
    )
    command = captured["command"]
    assert command[:3] == [sys.executable, "-m", "shift_dreamer.benchmark.entrypoint"]
    assert "--detector-config" in command
    assert str(run_dir.resolve()) in command
    assert captured["check"] is False
    assert captured["env"]["MUJOCO_GL"] == "egl"
    assert (run_dir / "exit_code.txt").read_text() == "0\n"


def test_detector_launcher_propagates_distributional_latent_artifact_dir(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    artifact_dir = tmp_path / "latent-v3"
    _, run_dir = run_detector_shift(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        200,
        abrupt_schedule("mass", 100, 1.5),
        DetectorConfig(),
        distributional_latent_artifact_dir=artifact_dir,
    )

    config = json.loads((run_dir / "config.json").read_text())
    assert config["distributional_latent"] is True
    command = captured["command"]
    assert "--distributional-latent-artifact-dir" in command
    assert str(artifact_dir.resolve()) in command



def test_detector_launcher_persists_and_propagates_shift_sensitive_config(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    shift_config = ShiftSensitiveConfig(
        enabled=True, transition_weight=0.2, delta_weight=0.1, hidden_dim=16, rank=4
    )

    returncode, run_dir = run_detector_shift(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        200,
        abrupt_schedule("mass", 100, 1.5),
        DetectorConfig(),
        shift_sensitive_config=shift_config,
    )

    config = json.loads((run_dir / "config.json").read_text())
    expected = asdict(shift_config)
    assert returncode == 0
    expected["horizons"] = list(expected["horizons"])
    assert config["shift_sensitive_config"] == expected
    assert json.loads((run_dir / "shift_sensitive_config.json").read_text()) == expected
    command = captured["command"]
    assert "--shift-sensitive-config" in command
    assert str((run_dir / "shift_sensitive_config.json").resolve()) in command


def test_shift_sensitive_config_changes_identity_digest() -> None:
    kwargs = dict(
        task="dmc_cartpole_swingup",
        seed=0,
        steps=200,
        schedule=abrupt_schedule("mass", 100, 1.5),
        detector_config=DetectorConfig(),
    )
    baseline = detector_shift_config(**kwargs)
    enabled = detector_shift_config(
        **kwargs, shift_sensitive_config=ShiftSensitiveConfig(enabled=True)
    )
    from shift_dreamer.experiments.identity import config_digest

    assert config_digest(baseline) != config_digest(enabled)


def test_detector_launcher_cli_rejects_malformed_shift_sensitive_config(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )
    path = tmp_path / "shift_sensitive.json"
    path.write_text(
        json.dumps(
            {
                "enabled": "false",
                "transition_weight": 0.1,
                "delta_weight": 0.05,
                "hidden_dim": 16,
                "rank": 4,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_detector_shift.py",
            "--upstream",
            str(tmp_path / "upstream"),
            "--output-root",
            str(tmp_path / "outputs"),
            "--task",
            "dmc_cartpole_swingup",
            "--seed",
            "0",
            "--schedule-kind",
            "abrupt",
            "--shift-sensitive-config",
            str(path),
        ],
    )

    import pytest

    with pytest.raises(ValueError, match="enabled"):
        main()


def test_disabled_detector_payload_preserves_legacy_identity_fields() -> None:
    payload = detector_config_payload(DetectorConfig())
    assert set(payload) == {
        "warmup_steps",
        "threshold",
        "drift",
        "min_dwell",
        "cooldown",
        "hysteresis",
        "min_zscore",
        "persistence",
        "two_sided",
    }


def test_detector_launcher_cli_persists_slow_config(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_detector_shift.py",
            "--upstream",
            str(tmp_path / "upstream"),
            "--output-root",
            str(tmp_path / "outputs"),
            "--task",
            "dmc_cartpole_swingup",
            "--seed",
            "0",
            "--steps",
            "200",
            "--schedule-kind",
            "gradual",
            "--slow-enabled",
            "--slow-window",
            "16",
            "--slow-threshold",
            "5.0",
            "--slow-drift",
            "0.2",
            "--slow-min-zscore",
            "0.3",
            "--slow-persistence",
            "2",
        ],
    )

    assert main() == 0
    run_dir = next((tmp_path / "outputs").iterdir())
    config = json.loads((run_dir / "config.json").read_text())
    assert config["detector_config"]["slow_enabled"] is True
    assert config["detector_config"]["slow_window"] == 16
    assert config["detector_config"]["slow_persistence"] == 2
    assert captured["check"] is False


def test_detector_launcher_enables_adapter_and_boundary_replay_explicitly(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    router_config = RouterConfig(
        capacity=8, top_k=2, context_dim=3, rank=8, novelty_threshold=0.2
    )

    returncode, run_dir = run_detector_shift(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        500,
        abrupt_schedule("mass", 250, 1.5),
        DetectorConfig(),
        router_config=router_config,
        boundary_replay=True,
    )

    config = json.loads((run_dir / "config.json").read_text())
    command = captured["command"]
    assert returncode == 0
    assert config["method"] == "shift-dreamer-adapter-replay"
    assert config["router_config"] == asdict(router_config)
    assert config["boundary_replay"] is True
    assert json.loads((run_dir / "adapter_config.json").read_text()) == asdict(
        router_config
    )
    assert "--adapter-config" in command
    assert "--boundary-replay" in command


def test_detector_launcher_enables_trainable_adapters_explicitly(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    router_config = RouterConfig(capacity=2, top_k=2, context_dim=3, rank=2)
    _, run_dir = run_detector_shift(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        500,
        abrupt_schedule("mass", 250, 1.5),
        DetectorConfig(),
        router_config=router_config,
        trainable_adapters=True,
    )

    config = json.loads((run_dir / "config.json").read_text())
    assert config["method"] == "shift-dreamer-trainable-adapter"
    assert config["trainable_adapters"] is True
    assert "--trainable-adapters" in captured["command"]


def test_detector_launcher_persists_shadow_config_and_identity(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_detector_shift.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_detector_shift.subprocess.run", fake_run)
    shadow = ShadowConfig(sync_interval=20, rebaseline_dwell=10)
    _, run_dir = run_detector_shift(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        200,
        abrupt_schedule("mass", 100, 1.5),
        DetectorConfig(two_sided=True),
        shadow_config=shadow,
    )

    config = json.loads((run_dir / "config.json").read_text())
    assert config["method"] == "dreamerv3-shadow-detector"
    assert config["shadow_config"] == asdict(shadow)
    assert json.loads((run_dir / "shadow_config.json").read_text()) == asdict(shadow)
    assert "--shadow-config" in captured["command"]

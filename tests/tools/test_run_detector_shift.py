import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from shift_dreamer.benchmark.schedule import abrupt_schedule, schedule_digest
from shift_dreamer.detector import DetectorConfig
from tools.run_detector_shift import run_detector_shift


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
    assert config["detector_config"] == asdict(detector_config)
    assert json.loads((run_dir / "detector_config.json").read_text()) == asdict(
        detector_config
    )
    command = captured["command"]
    assert command[:3] == [sys.executable, "-m", "shift_dreamer.benchmark.entrypoint"]
    assert "--detector-config" in command
    assert str(run_dir.resolve()) in command
    assert captured["check"] is False
    assert captured["env"]["MUJOCO_GL"] == "egl"
    assert (run_dir / "exit_code.txt").read_text() == "0\n"

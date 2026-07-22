import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from shift_dreamer.benchmark.schedule import abrupt_schedule, schedule_digest
from tools.run_shift_baseline import run_shift_baseline


def test_shift_launcher_reserves_identity_and_passes_schedule(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "tools.run_shift_baseline.require_verified_upstream", lambda _root: None
    )

    def fake_run(command, check, env):
        captured.update(command=command, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.run_shift_baseline.subprocess.run", fake_run)
    schedule = abrupt_schedule("mass", 1000, 1.5)

    returncode, run_dir = run_shift_baseline(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        2000,
        schedule,
    )

    config = json.loads((run_dir / "config.json").read_text())
    schedule_config = json.loads((run_dir / "schedule.json").read_text())
    command = captured["command"]
    assert returncode == 0
    assert config["schedule_digest"] == schedule_digest(schedule)
    assert config["schedule"] == schedule.to_config()
    assert schedule_config == schedule.to_config()
    assert command[:3] == [sys.executable, "-m", "shift_dreamer.benchmark.entrypoint"]
    assert str(run_dir.resolve()) in command
    assert captured["check"] is False
    assert captured["env"]["MUJOCO_GL"] == "egl"
    assert (run_dir / "exit_code.txt").read_text() == "0\n"


def test_shift_launcher_preserves_explicit_render_backend(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setattr(
        "tools.run_shift_baseline.require_verified_upstream", lambda _root: None
    )
    monkeypatch.setattr(
        "tools.run_shift_baseline.subprocess.run",
        lambda command, check, env: captured.update(env=env)
        or SimpleNamespace(returncode=0),
    )

    run_shift_baseline(
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        2000,
        abrupt_schedule("mass", 1000, 1.5),
    )

    assert captured["env"]["MUJOCO_GL"] == "osmesa"
    assert os.environ["MUJOCO_GL"] == "osmesa"


def test_duplicate_shift_run_is_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tools.run_shift_baseline.require_verified_upstream", lambda _root: None
    )
    monkeypatch.setattr(
        "tools.run_shift_baseline.subprocess.run",
        lambda command, check, env: SimpleNamespace(returncode=0),
    )
    arguments = (
        tmp_path / "upstream",
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        2000,
        abrupt_schedule("mass", 1000, 1.5),
    )
    run_shift_baseline(*arguments)

    with pytest.raises(FileExistsError, match="run already exists"):
        run_shift_baseline(*arguments)

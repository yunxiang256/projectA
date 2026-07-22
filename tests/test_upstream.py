import sys
from pathlib import Path
from types import SimpleNamespace

from shift_dreamer.upstream import build_upstream_command
from tools.run_baseline import run_baseline


def test_command_runs_copied_upstream_main(tmp_path: Path) -> None:
    root = tmp_path / "dreamerv3_upstream"
    main = root / "dreamerv3" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text("print('ok')\n", encoding="utf-8")

    command = build_upstream_command(root, ["--configs", "debug"])

    assert command == [sys.executable, str(main), "--configs", "debug"]


def test_run_baseline_reserves_identity_before_subprocess(
    tmp_path: Path, monkeypatch
) -> None:
    upstream = tmp_path / "upstream"
    main = upstream / "dreamerv3" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text("print('ok')\n", encoding="utf-8")
    captured: list[list[str]] = []
    monkeypatch.setattr(
        "tools.run_baseline.require_verified_upstream", lambda _root: None
    )
    monkeypatch.setattr(
        "tools.run_baseline.subprocess.run",
        lambda command, check: captured.append(command)
        or SimpleNamespace(returncode=0),
    )

    returncode, run_dir = run_baseline(
        upstream,
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        200,
    )

    assert returncode == 0
    assert (run_dir / "identity.json").is_file()
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "exit_code.txt").read_text(encoding="utf-8") == "0\n"
    assert str(run_dir) in captured[0]
    assert captured[0][-1] == "jsonl"
    assert "--run.envs" in captured[0]

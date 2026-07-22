import json
from pathlib import Path

from tools.write_gate_report import write_gate_report


def test_gate_report_contains_measured_run_evidence(tmp_path: Path) -> None:
    run_dirs = []
    for seed in range(3):
        run_dir = tmp_path / f"run-{seed}"
        run_dir.mkdir()
        (run_dir / "identity.json").write_text(
            json.dumps(
                {
                    "method": "dreamerv3",
                    "task": "dmc_cartpole_swingup",
                    "seed": seed,
                    "digest": f"abc{seed}",
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 2000, "episode/score": 12.5, "fps/policy": 4.0})
            + "\n",
            encoding="utf-8",
        )
        run_dirs.append(run_dir)

    output = tmp_path / "gate.md"
    write_gate_report(run_dirs, output)

    text = output.read_text(encoding="utf-8")
    assert "dmc_cartpole_swingup" in text
    assert "12.5" in text
    assert "PASS" in text


def test_gate_report_reads_scores_file_when_score_is_not_in_metrics(
    tmp_path: Path,
) -> None:
    run_dirs = []
    for seed in range(3):
        run_dir = tmp_path / f"run-{seed}"
        run_dir.mkdir()
        (run_dir / "identity.json").write_text(
            json.dumps({"task": "dummy", "seed": seed, "digest": "abc"}),
            encoding="utf-8",
        )
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 2000, "fps/policy": 4.0}) + "\n",
            encoding="utf-8",
        )
        (run_dir / "scores.jsonl").write_text(
            json.dumps({"step": 2000, "episode/score": 12.5}) + "\n",
            encoding="utf-8",
        )
        run_dirs.append(run_dir)

    output = tmp_path / "gate.md"
    write_gate_report(run_dirs, output)

    assert "12.5" in output.read_text(encoding="utf-8")

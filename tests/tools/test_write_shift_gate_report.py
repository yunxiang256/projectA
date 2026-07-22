import json
import shutil
from pathlib import Path

import pytest

from shift_dreamer.benchmark.schedule import (
    abrupt_schedule,
    gradual_schedule,
    schedule_digest,
)
from tools.write_shift_gate_report import (
    validate_screening_matrix,
    write_shift_gate_report,
)


def make_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    schedule = abrupt_schedule("mass", 1000, 1.5)
    digest = schedule_digest(schedule)
    (run_dir / "identity.json").write_text(
        json.dumps(
            {
                "method": "dreamerv3-shift-benchmark",
                "task": "dmc_cartpole_swingup",
                "seed": 0,
                "digest": "run-digest",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "schedule": schedule.to_config(),
                "schedule_digest": digest,
                "steps": 1003,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "schedule.json").write_text(
        json.dumps(schedule.to_config()), encoding="utf-8"
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 1001, "fps/policy": 100.0}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "scores.jsonl").write_text(
        json.dumps({"step": 1001, "episode/score": 12.5}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
    (run_dir / "ckpt" / "checkpoint-1").mkdir(parents=True)
    oracle = run_dir / "oracle"
    oracle.mkdir()
    (oracle / "env000-instance000.jsonl").write_text("", encoding="utf-8")
    records = [
        json.dumps(
            {
                "call": 0,
                "reset": True,
                "next_step": 0,
                "schedule_digest": digest,
            }
        )
    ]
    for step in range(1001):
        state = schedule.state(step)
        records.append(
            json.dumps(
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
        )
    records.append(
        json.dumps(
            {
                "call": 1002,
                "reset": True,
                "next_step": 1001,
                "schedule_digest": digest,
            }
        )
    )
    (oracle / "env000-instance001.jsonl").write_text(
        "\n".join(records) + "\n", encoding="utf-8"
    )
    return run_dir


def test_valid_shift_run_produces_evidence_row(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    output = tmp_path / "gate.md"

    write_shift_gate_report([run_dir], output, expected_runs=1)

    text = output.read_text(encoding="utf-8")
    assert "dmc_cartpole_swingup" in text
    assert "abrupt-mass-1000-1.5" in text
    assert "12.5" in text
    assert "PASS" in text


def test_report_rejects_missing_score(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    (run_dir / "scores.jsonl").unlink()

    with pytest.raises(ValueError, match="required shift metrics missing"):
        write_shift_gate_report([run_dir], tmp_path / "gate.md", expected_runs=1)


def test_report_rejects_missing_oracle_log(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    shutil.rmtree(run_dir / "oracle")

    with pytest.raises(ValueError, match="oracle log missing"):
        write_shift_gate_report([run_dir], tmp_path / "gate.md", expected_runs=1)


def test_report_rejects_wrong_boundary_count(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "oracle" / "env000-instance001.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[1000]["boundary"] = True
    records[1001]["boundary"] = False
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="oracle state mismatch"):
        write_shift_gate_report([run_dir], tmp_path / "gate.md", expected_runs=1)


def test_report_rejects_truncated_oracle_log(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "oracle" / "env000-instance001.jsonl"
    records = path.read_text().splitlines()
    path.write_text("\n".join(records[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="oracle call count mismatch"):
        write_shift_gate_report([run_dir], tmp_path / "gate.md", expected_runs=1)


def test_report_rejects_nonzero_exit(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    (run_dir / "exit_code.txt").write_text("1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="run did not exit successfully"):
        write_shift_gate_report([run_dir], tmp_path / "gate.md", expected_runs=1)


def test_report_rejects_missing_checkpoint(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    shutil.rmtree(run_dir / "ckpt")

    with pytest.raises(ValueError, match="checkpoint missing"):
        write_shift_gate_report([run_dir], tmp_path / "gate.md", expected_runs=1)


def formal_matrix_evidence() -> list[dict[str, object]]:
    tasks = (
        "dmc_cartpole_swingup",
        "dmc_walker_walk",
        "dmc_cheetah_run",
    )
    schedules = (
        abrupt_schedule("mass", 1000, 1.5),
        gradual_schedule("mass", 750, 1250, 1.5),
    )
    return [
        {
            "task": task,
            "seed": seed,
            "schedule": schedule.name,
            "schedule_digest": schedule_digest(schedule),
        }
        for task in tasks
        for seed in range(3)
        for schedule in schedules
    ]


def test_formal_screening_matrix_requires_every_unique_combination() -> None:
    evidence = formal_matrix_evidence()
    validate_screening_matrix(evidence)

    evidence[-1] = evidence[0].copy()
    with pytest.raises(ValueError, match="screening matrix mismatch"):
        validate_screening_matrix(evidence)


def test_formal_screening_matrix_rejects_spoofed_schedule_digest() -> None:
    evidence = formal_matrix_evidence()
    evidence[0]["schedule_digest"] = "spoofed12345"

    with pytest.raises(ValueError, match="screening matrix mismatch"):
        validate_screening_matrix(evidence)

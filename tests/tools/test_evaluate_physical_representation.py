import json
from pathlib import Path

from tools.evaluate_physical_representation import evaluate_representations


def _write(path: Path, start: int, count: int, shifted_from: int | None = None) -> None:
    lines = []
    velocity = [0.0, 0.0]
    for step in range(start, start + count):
        state = [step * 0.1, step * 0.01, *velocity]
        velocity_delta = [0.0, 0.0]
        if shifted_from is not None and step >= shifted_from:
            velocity_delta = [1.0, -0.5]
        velocity = [velocity[0] + velocity_delta[0], velocity[1] + velocity_delta[1]]
        next_state = [state[0] + 0.1, state[1] + 0.01, *velocity]
        lines.append(
            json.dumps(
                {
                    "step": step,
                    "reset": False,
                    "state": state,
                    "action": [0.0],
                    "next_state": next_state,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_evaluator_reports_all_modes_and_hashes(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, 0, 40)
    _write(calibration, 40, 10)
    _write(evaluation, 50, 30, shifted_from=60)

    report = evaluate_representations(train, calibration, evaluation, 60)

    modes = report["modes"]
    assert isinstance(modes, dict)
    assert set(modes) == {
        "delta",
        "velocity_delta",
        "position_delta",
        "second_difference",
    }
    train_hash = report["train_sha256"]
    assert isinstance(train_hash, str)
    assert len(train_hash) == 64
    velocity_result = modes["velocity_delta"]
    assert isinstance(velocity_result, dict)
    assert velocity_result["auroc"] is not None
    assert velocity_result["first_detection_delay"] is not None


def test_stationary_report_contains_false_alarm_metric(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, 0, 40)
    _write(calibration, 40, 10)
    _write(evaluation, 50, 30)

    report = evaluate_representations(train, calibration, evaluation, None)

    modes = report["modes"]
    assert isinstance(modes, dict)
    for result in modes.values():
        assert isinstance(result, dict)
        assert result["auroc"] is None
        assert "false_alarm_rate_per_10k" in result

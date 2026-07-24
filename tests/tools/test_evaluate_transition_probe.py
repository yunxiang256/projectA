import json
from pathlib import Path

from tools.evaluate_transition_probe import ProbeEvalConfig, evaluate_probe


def write_records(path: Path, shifted_from: int | None = None) -> None:
    lines = []
    for step in range(20):
        state = float(step)
        next_state = state + 1.0
        if shifted_from is not None and step >= shifted_from:
            next_state += 10.0
        lines.append(
            json.dumps(
                {
                    "step": step,
                    "reset": False,
                    "state": [state],
                    "action": [0.0],
                    "next_state": [next_state],
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_probe_evaluator_passes_synthetic_abrupt_shift(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    write_records(train)
    write_records(evaluation, shifted_from=10)

    result = evaluate_probe(
        train,
        evaluation,
        shift_step=10,
        config=ProbeEvalConfig(threshold=100.0, persistence=1),
    )

    assert result["auroc"] == 1.0
    assert result["first_detection_delay"] == 0
    assert result["missing_boundary"] is False
    assert result["passes_hard_gate"] is True


def test_probe_evaluator_reports_stationary_false_alarms(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    write_records(train)
    write_records(evaluation)

    result = evaluate_probe(
        train,
        evaluation,
        shift_step=None,
        config=ProbeEvalConfig(threshold=100.0, persistence=1),
    )

    assert result["auroc"] is None
    assert result["false_alarm_rate_per_10k"] == 0.0
    assert result["passes_hard_gate"] is True



def test_probe_evaluator_uses_knn_calibration_artifact(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "eval.jsonl"

    def write(path: Path, shifted_from: int | None = None) -> None:
        lines = []
        for step in range(20):
            state = float((step % 10) - 5)
            next_state = state * state + 0.01 * (step % 3)
            if shifted_from is not None and step >= shifted_from:
                next_state += 5.0
            lines.append(
                json.dumps(
                    {
                        "step": step,
                        "reset": False,
                        "state": [state],
                        "action": [float(step % 2)],
                        "next_state": [next_state],
                    }
                )
            )
        path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

    write(train)
    write(calibration)
    write(evaluation, shifted_from=10)

    result = evaluate_probe(
        train,
        evaluation,
        shift_step=10,
        config=ProbeEvalConfig(
            probe_mode="knn",
            knn_k=3,
            knn_target="delta",
            calibration_quantile=0.9,
            threshold=1e9,
            persistence=1,
        ),
        calibration_path=calibration,
    )

    assert result["probe_mode"] == "knn"
    assert result["knn_target"] == "delta"
    assert result["calibration_count"] == 20
    assert result["threshold"] < 1e9

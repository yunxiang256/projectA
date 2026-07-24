import json
from pathlib import Path

from tools.evaluate_online_transition_probe import (
    OnlineProbeEvalConfig,
    evaluate_online_probe,
)


def write_records(
    path: Path,
    shifted_from: int | None = None,
    start_step: int = 0,
) -> None:
    lines = []
    for offset in range(20):
        step = start_step + offset
        state = float(offset % 4)
        next_state = state + 1.0
        if shifted_from is not None and step >= shifted_from:
            next_state += 8.0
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
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def test_online_evaluator_emits_boundary_and_metrics(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    write_records(train)
    write_records(calibration, start_step=20)
    write_records(evaluation, shifted_from=50, start_step=40)

    result = evaluate_online_probe(
        train,
        calibration,
        evaluation,
        shift_step=50,
        config=OnlineProbeEvalConfig(
            knn_k=3,
            knn_target="delta",
            drift=0.1,
            threshold=1.0,
            persistence=1,
            reference_update_pvalue=0.2,
        ),
    )

    assert result["auroc"] == 1.0
    assert result["first_detection_delay"] == 0
    assert result["missing_boundary"] is False
    assert result["boundaries"]
    assert result["stream_start_step"] == 40
    assert result["passes_hard_gate"] is True


def test_online_evaluator_counts_stationary_false_alarms(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    write_records(train)
    write_records(calibration, start_step=20)
    write_records(evaluation, start_step=40)

    result = evaluate_online_probe(
        train,
        calibration,
        evaluation,
        shift_step=None,
        config=OnlineProbeEvalConfig(
            knn_k=3,
            knn_target="delta",
            drift=0.1,
            threshold=1.0,
            persistence=1,
        ),
    )

    assert result["auroc"] is None
    assert result["false_alarm_rate_per_10k"] == 0.0
    assert result["passes_hard_gate"] is True

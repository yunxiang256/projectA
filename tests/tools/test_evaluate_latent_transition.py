import json
from pathlib import Path

from tools.evaluate_latent_transition import evaluate_latent_transition


def _write(path: Path, start: int, count: int, shifted_from: int | None = None) -> None:
    lines = []
    for step in range(start, start + count):
        residual = [0.0, 0.0]
        if shifted_from is not None and step >= shifted_from:
            residual = [1.0, -1.0]
        lines.append(
            json.dumps(
                {
                    "step": step,
                    "reset": False,
                    "posterior": [step * 0.1, 0.0],
                    "action": [0.0],
                    "prior_next": [0.0, 0.0],
                    "posterior_next": residual,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_latent_evaluator_reports_gate_metrics(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, 0, 40)
    _write(calibration, 40, 10)
    _write(evaluation, 50, 30, shifted_from=60)

    report = evaluate_latent_transition(train, calibration, evaluation, 60)

    assert report["auroc"] is not None
    assert report["first_detection_delay"] is not None
    train_hash = report["train_sha256"]
    assert isinstance(train_hash, str)
    assert len(train_hash) == 64


def test_latent_evaluator_stationary_control(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, 0, 40)
    _write(calibration, 40, 10)
    _write(evaluation, 50, 30)

    report = evaluate_latent_transition(train, calibration, evaluation, None)

    assert report["auroc"] is None
    assert "false_alarm_rate_per_10k" in report

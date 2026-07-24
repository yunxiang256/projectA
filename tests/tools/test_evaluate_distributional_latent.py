import json
from pathlib import Path

import pytest

from shift_dreamer.distributional_latent import DistributionalLatentRecord
from tools.evaluate_distributional_latent import (
    DistributionalLatentEvalConfig,
    evaluate_distributional_latent,
    evaluate_distributional_latent_records,
)


def _record(step: int, shifted: bool = False) -> dict[str, object]:
    value = 2.0 if shifted else 0.0
    logits = [[0.0, 1.0], [1.0, 0.0]]
    posterior_logits = [[1.0, 0.0], [0.0, 1.0]] if shifted else logits
    return {
        "schema_version": 2,
        "step": step,
        "reset": False,
        "posterior_deter": [0.0, 0.0],
        "action": [0.0],
        "prior_deter_next": [value, value],
        "posterior_deter_next": [value, value],
        "prior_logits_next": logits,
        "posterior_logits_next": posterior_logits,
    }


def _write(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def _config() -> DistributionalLatentEvalConfig:
    return DistributionalLatentEvalConfig(
        knn_k=2,
        calibration_quantile=0.95,
        persistence=2,
        cusum_drift=0.1,
        cusum_threshold=1.0,
        auroc_min=0.85,
        false_alarm_rate_max=1.0,
        delay_max=10,
    )


def test_shifted_stream_reports_channel_metrics_and_passes_gate(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, [_record(step) for step in range(10)])
    _write(calibration, [_record(step + 10) for step in range(10)])
    _write(
        evaluation,
        [_record(step) for step in range(20)]
        + [_record(step, shifted=True) for step in range(20, 30)],
    )

    report = evaluate_distributional_latent(
        train, calibration, evaluation, shift_step=20, config=_config()
    )

    assert report["auroc"] >= 0.85
    assert report["first_detection_delay"] is not None
    assert "channel_auroc" in report
    assert report["passes_latent_gate"] is True


def test_shift_labels_use_evaluation_order_for_offset_steps(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, [_record(step + 1000) for step in range(10)])
    _write(calibration, [_record(step + 1010) for step in range(10)])
    _write(
        evaluation,
        [_record(step + 2000) for step in range(20)]
        + [_record(step + 2020, shifted=True) for step in range(10)],
    )

    report = evaluate_distributional_latent(
        train, calibration, evaluation, shift_step=20, config=_config()
    )

    assert report["auroc"] >= 0.85
    assert report["first_detection_delay"] is not None
    assert report["passes_latent_gate"] is True


def test_stationary_stream_reports_false_alarm_rate(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    _write(train, [_record(step) for step in range(10)])
    _write(calibration, [_record(step + 10) for step in range(10)])
    _write(evaluation, [_record(step + 20) for step in range(20)])

    report = evaluate_distributional_latent(
        train, calibration, evaluation, shift_step=None, config=_config()
    )

    assert report["shift_step"] is None
    assert report["false_alarm_rate_per_10k"] <= 1.0
    assert report["passes_latent_gate"] is True


def test_invalid_calibration_quantile_is_rejected() -> None:
    with pytest.raises(ValueError, match="quantile"):
        DistributionalLatentEvalConfig(calibration_quantile=1.0)

def _record_object(step: int, shifted: bool = False) -> DistributionalLatentRecord:
    payload = _record(step, shifted)
    return DistributionalLatentRecord(
        step=step,
        posterior_deter=tuple(payload["posterior_deter"]),
        action=tuple(payload["action"]),
        prior_deter_next=tuple(payload["prior_deter_next"]),
        posterior_deter_next=tuple(payload["posterior_deter_next"]),
        prior_logits_next=tuple(tuple(row) for row in payload["prior_logits_next"]),
        posterior_logits_next=tuple(
            tuple(row) for row in payload["posterior_logits_next"]
        ),
    )


def test_record_evaluator_uses_local_order_for_offset_steps() -> None:
    train = [_record_object(step + 1000) for step in range(10)]
    calibration = [_record_object(step + 1010) for step in range(10)]
    evaluation = [_record_object(step + 4000) for step in range(20)] + [
        _record_object(step + 4020, shifted=True) for step in range(10)
    ]

    report = evaluate_distributional_latent_records(
        train, calibration, evaluation, shift_step=20, config=_config()
    )

    assert report["auroc"] >= 0.85
    assert report["first_detection_delay"] is not None
    assert report["passes_latent_gate"] is True

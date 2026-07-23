import json
from pathlib import Path

import pytest

from shift_dreamer.detector import DetectorConfig
from shift_dreamer.detector_calibration import (
    CalibrationCase,
    evaluate_case,
    load_events,
    rank_configs,
)

CHANNELS = ("dynamics", "observation", "reward")
DIAGNOSTICS = {
    *(f"{channel}/z" for channel in CHANNELS),
    *(f"{channel}/cusum" for channel in CHANNELS),
    "armed",
    "cooldown_remaining",
}


def event(step: int, value: float, boundary: bool = False) -> dict[str, object]:
    return {
        "step": step,
        "env_index": 0,
        "residuals": {channel: value for channel in CHANNELS},
        "change_probability": 1.0 if boundary else 0.0,
        "dominant_channel": "mixed",
        "boundary": boundary,
        "regime": 0,
        "diagnostics": {key: 0.0 for key in DIAGNOSTICS},
    }


def write_events(path: Path, values: list[float]) -> None:
    path.write_text(
        "\n".join(
            json.dumps(event(step, value))
            for step, value in enumerate(values)
        )
        + "\n",
        encoding="utf-8",
    )


def config() -> DetectorConfig:
    return DetectorConfig(
        warmup_steps=10,
        threshold=6.0,
        drift=0.5,
        min_dwell=1,
        cooldown=100,
        min_zscore=1.0,
        persistence=1,
    )


def test_load_events_rejects_oracle_metadata(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    record = event(0, 0.1)
    record["oracle_regime"] = 1
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="oracle metadata"):
        load_events(path)


def test_load_events_rejects_negative_regime(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    record = event(0, 0.1)
    record["regime"] = -1
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="detector event types"):
        load_events(path)


def test_evaluate_case_reports_detection_and_false_alarms(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    write_events(path, [0.1] * 20 + [5.0] * 20)

    result = evaluate_case(path, shift_step=20, config=config(), auc_horizon=10)

    assert result["event_count"] == 40
    assert result["pre_false_alarms"] == 0
    assert result["missing_boundary"] is False
    assert isinstance(result["first_detection_delay"], int)
    assert result["first_detection_delay"] <= 2
    assert result["post_extra_alarms"] == 0
    assert result["auroc"] is not None


def test_tie_aware_auroc_is_half_for_identical_scores(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(event(step, 0.1))
            for step in range(20)
        )
        + "\n",
        encoding="utf-8",
    )

    result = evaluate_case(
        path,
        shift_step=10,
        config=DetectorConfig(warmup_steps=0),
        auc_horizon=5,
    )

    assert result["auroc"] == pytest.approx(0.5)


def test_rank_configs_is_deterministic_and_prioritizes_missing(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    write_events(path, [0.1] * 20 + [5.0] * 20)
    cases = (CalibrationCase("case", path, 20),)
    configs = (
        DetectorConfig(
            warmup_steps=10,
            threshold=6.0,
            min_dwell=1,
            cooldown=100,
            persistence=1,
        ),
        DetectorConfig(
            warmup_steps=0,
            threshold=6.0,
            min_dwell=1,
            cooldown=100,
            persistence=1,
        ),
    )

    ranked = rank_configs(cases, configs, auc_horizon=10)

    assert len(ranked) == 2
    assert (
        ranked[0]["aggregate"]["missing_boundaries"]
        <= ranked[1]["aggregate"]["missing_boundaries"]
    )
    assert ranked == rank_configs(cases, configs, auc_horizon=10)

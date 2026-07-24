import json
import sys
from pathlib import Path

import pytest

from shift_dreamer.detector import DetectorConfig
from tools import run_detector_shift
from tools.calibrate_detector import run_calibration

CHANNELS = ("dynamics", "observation", "reward")
DIAGNOSTICS = {
    *(f"{channel}/z" for channel in CHANNELS),
    *(f"{channel}/cusum" for channel in CHANNELS),
    "armed",
    "cooldown_remaining",
}


def make_event(step: int, value: float) -> dict[str, object]:
    return {
        "step": step,
        "env_index": 0,
        "residuals": {channel: value for channel in CHANNELS},
        "change_probability": 0.0,
        "dominant_channel": "mixed",
        "boundary": False,
        "regime": 0,
        "diagnostics": {key: 0.0 for key in DIAGNOSTICS},
    }


def write_events(path: Path, count: int, shift: int) -> None:
    path.write_text(
        "\n".join(
            json.dumps(make_event(step, 5.0 if step >= shift else 0.1))
            for step in range(count)
        )
        + "\n",
        encoding="utf-8",
    )


def test_run_calibration_writes_ranked_calibration_and_holdout(
    tmp_path: Path,
) -> None:
    calibration_events = tmp_path / "calibration.jsonl"
    validation_events = tmp_path / "validation.jsonl"
    write_events(calibration_events, 40, 20)
    write_events(validation_events, 30, 15)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "auc_horizon": 10,
                "top_k": 1,
                "calibration": [
                    {
                        "name": "calibration",
                        "events": str(calibration_events),
                        "shift_step": 20,
                    }
                ],
                "validation": [
                    {
                        "name": "validation",
                        "events": str(validation_events),
                        "shift_step": 15,
                    }
                ],
                "grid": {
                    "warmup_steps": [10],
                    "threshold": [6.0],
                    "drift": [0.5],
                    "min_dwell": [1],
                    "cooldown": [100],
                    "hysteresis": [0.5],
                    "min_zscore": [1.0],
                    "persistence": [1],
                },
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "report.json"
    report = run_calibration(manifest, output)

    assert output.is_file()
    assert report["candidate_count"] == 1
    assert len(report["calibration"]) == 1
    assert report["validation"][0]["cases"][0]["name"] == "validation"
    assert report["manifest_digest"]
    assert report["validation"][0]["ranking_source"] == "calibration"


def test_run_calibration_rejects_overlapping_splits(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    write_events(events, 10, 5)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "auc_horizon": 5,
                "calibration": [
                    {"name": "a", "events": str(events), "shift_step": 5}
                ],
                "validation": [
                    {"name": "b", "events": str(events), "shift_step": 5}
                ],
                "grid": {"warmup_steps": [0]},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="disjoint"):
        run_calibration(manifest, tmp_path / "report.json")


def test_launcher_accepts_detector_persistence_flags(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(*args, **kwargs):
        captured["detector_config"] = args[6]
        return 0, Path("run")

    monkeypatch.setattr(run_detector_shift, "run_detector_shift", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_detector_shift.py",
            "--task",
            "dmc_cartpole_swingup",
            "--seed",
            "0",
            "--schedule-kind",
            "abrupt",
            "--min-zscore",
            "3.0",
            "--persistence",
            "5",
        ],
    )

    assert run_detector_shift.main() == 0
    config = captured["detector_config"]
    assert isinstance(config, DetectorConfig)
    assert config.min_zscore == 3.0
    assert config.persistence == 5

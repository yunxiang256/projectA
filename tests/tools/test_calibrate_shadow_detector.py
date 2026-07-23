import json
from pathlib import Path

from tools.calibrate_shadow_detector import run_calibration


def write_events(path: Path, count: int, shift: int, *, slow: bool = False) -> None:
    lines = []
    for step in range(count):
        value = 0.1 if step < shift else 2.0
        channels = ("dynamics", "observation", "reward")
        diagnostics = {
            **{f"{channel}/z": 0.0 for channel in channels},
            **{f"{channel}/cusum": 0.0 for channel in channels},
            **{f"{channel}/cusum_pos": 0.0 for channel in channels},
            **{f"{channel}/cusum_neg": 0.0 for channel in channels},
            "armed": 1.0,
            "cooldown_remaining": 0.0,
        }
        if slow:
            diagnostics.update(
                {
                    f"slow/{channel}/{name}": 0.0
                    for channel in channels
                    for name in ("z", "cusum", "cusum_pos", "cusum_neg")
                }
            )
        lines.append(
            json.dumps(
                {
                    "step": step,
                    "env_index": 0,
                    "residuals": {
                        "dynamics": value,
                        "observation": value,
                        "reward": value,
                    },
                    "change_probability": 0.0,
                    "dominant_channel": "mixed",
                    "boundary": False,
                    "regime": 0,
                    "diagnostics": diagnostics,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_shadow_calibration_uses_disjoint_holdout(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration.jsonl"
    validation = tmp_path / "validation.jsonl"
    write_events(calibration, 30, 15)
    write_events(validation, 30, 15)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "auc_horizon": 5,
                "top_k": 1,
                "calibration": [
                    {"name": "cal", "events": str(calibration), "shift_step": 15}
                ],
                "validation": [
                    {"name": "val", "events": str(validation), "shift_step": 15}
                ],
                "grid": {"two_sided": [True]},
            }
        ),
        encoding="utf-8",
    )

    report = run_calibration(manifest, tmp_path / "report.json")

    assert report["candidate_count"] == 1
    assert report["validation"][0]["ranking_source"] == "calibration"
    assert report["validation"][0]["config"]["two_sided"] is True


def test_slow_calibration_case_accepts_slow_diagnostics(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration-slow.jsonl"
    validation = tmp_path / "validation-slow.jsonl"
    write_events(calibration, 30, 15, slow=True)
    write_events(validation, 30, 15, slow=True)
    manifest = tmp_path / "manifest-slow.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "auc_horizon": 5,
                "top_k": 1,
                "calibration": [
                    {
                        "name": "cal",
                        "events": str(calibration),
                        "shift_step": 15,
                        "slow_enabled": True,
                    }
                ],
                "validation": [
                    {
                        "name": "val",
                        "events": str(validation),
                        "shift_step": 15,
                        "slow_enabled": True,
                    }
                ],
                "grid": {"slow_enabled": [True]},
            }
        ),
        encoding="utf-8",
    )

    report = run_calibration(manifest, tmp_path / "report-slow.json")

    assert report["candidate_count"] == 1
    assert report["validation"][0]["config"]["slow_enabled"] is True

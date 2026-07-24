import json
from pathlib import Path

from tools.evaluate_multitimescale_screening import evaluate_manifest


def write_events(path: Path, values: list[float], *, oracle: bool = False) -> None:
    channels = ("dynamics", "observation", "reward")
    lines = []
    for step, value in enumerate(values):
        diagnostics = {
            **{f"{channel}/z": 0.0 for channel in channels},
            **{f"{channel}/cusum": 0.0 for channel in channels},
            **{f"{channel}/cusum_pos": 0.0 for channel in channels},
            **{f"{channel}/cusum_neg": 0.0 for channel in channels},
            "armed": 1.0,
            "cooldown_remaining": 0.0,
        }
        event = {
            "step": step,
            "env_index": 0,
            "residuals": {channel: value for channel in channels},
            "change_probability": 0.0,
            "dominant_channel": "mixed",
            "boundary": False,
            "regime": 0,
            "diagnostics": diagnostics,
        }
        if oracle:
            event["oracle_label"] = 1
        lines.append(json.dumps(event))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_run(
    root: Path, name: str, values: list[float], *, oracle: bool = False
) -> Path:
    run = root / name
    (run / "ckpt").mkdir(parents=True)
    (run / "ckpt" / "latest").write_text("checkpoint\n", encoding="utf-8")
    (run / "exit_code.txt").write_text("0\n", encoding="utf-8")
    write_events(run / "detector-events.jsonl", values, oracle=oracle)
    return run


def write_manifest(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "auc_horizon": 5,
                "config": {
                    "warmup_steps": 3,
                    "threshold": 1.0,
                    "drift": 0.0,
                    "min_dwell": 1,
                    "cooldown": 0,
                    "hysteresis": 0.5,
                    "min_zscore": 0.0,
                    "persistence": 1,
                    "two_sided": True,
                },
                "records": records,
            }
        ),
        encoding="utf-8",
    )


def test_evaluator_records_digest_and_fails_gradual_only(tmp_path: Path) -> None:
    abrupt = make_run(tmp_path, "abrupt", [0.0] * 6 + [1.0] * 6)
    gradual = make_run(tmp_path, "gradual", [0.0] * 12)
    manifest = tmp_path / "manifest.json"
    write_manifest(
        manifest,
        [
            {
                "run": str(abrupt),
                "events": str(abrupt / "detector-events.jsonl"),
                "schedule": "abrupt",
                "shift_step": 6,
                "task": "cartpole",
            },
            {
                "run": str(gradual),
                "events": str(gradual / "detector-events.jsonl"),
                "schedule": "gradual",
                "shift_step": 6,
                "task": "cartpole",
            },
        ],
    )

    report = evaluate_manifest(manifest, tmp_path / "report.json")

    assert report["status"] == "FAIL_GRADUAL"
    assert len(report["records"]) == 2
    assert report["records"][0]["event_sha256"]
    assert report["records"][0]["metrics"]["missing_boundary"] is False
    assert json.loads((tmp_path / "report.json").read_text())["status"] == (
        "FAIL_GRADUAL"
    )


def test_evaluator_blocks_missing_checkpoint_and_oracle_events(tmp_path: Path) -> None:
    run = make_run(tmp_path, "blocked", [0.0] * 8)
    (run / "ckpt" / "latest").unlink()
    manifest = tmp_path / "missing.json"
    write_manifest(
        manifest,
        [
            {
                "run": str(run),
                "events": str(run / "detector-events.jsonl"),
                "schedule": "abrupt",
                "shift_step": 4,
                "task": "cartpole",
            }
        ],
    )
    report = evaluate_manifest(manifest, tmp_path / "missing-report.json")
    assert report["status"] == "BLOCKED_INPUT"
    assert "checkpoint" in report["errors"][0]

    oracle_run = make_run(tmp_path, "oracle", [0.0] * 8, oracle=True)
    oracle_manifest = tmp_path / "oracle.json"
    write_manifest(
        oracle_manifest,
        [
            {
                "run": str(oracle_run),
                "events": str(oracle_run / "detector-events.jsonl"),
                "schedule": "abrupt",
                "shift_step": 4,
                "task": "cartpole",
            }
        ],
    )
    oracle_report = evaluate_manifest(
        oracle_manifest, tmp_path / "oracle-report.json"
    )
    assert oracle_report["status"] == "BLOCKED_INPUT"
    assert "oracle" in oracle_report["errors"][0]


def test_evaluator_accepts_expanded_slow_config(tmp_path: Path) -> None:
    run = make_run(tmp_path, "slow", [0.0] * 6 + [1.0] * 6)
    manifest = tmp_path / "slow.json"
    write_manifest(
        manifest,
        [
            {
                "run": str(run),
                "events": str(run / "detector-events.jsonl"),
                "schedule": "abrupt",
                "shift_step": 6,
                "task": "cartpole",
            }
        ],
    )
    payload = json.loads(manifest.read_text())
    payload["config"] = {
        **payload["config"],
        "slow_enabled": True,
        "slow_window": 8,
        "slow_threshold": 2.0,
        "slow_drift": 0.1,
        "slow_min_zscore": 0.1,
        "slow_persistence": 1,
    }
    # The fast synthetic event log is intentionally incompatible with slow mode.
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    report = evaluate_manifest(manifest, tmp_path / "slow-report.json")
    assert report["status"] == "BLOCKED_INPUT"

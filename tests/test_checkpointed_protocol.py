from pathlib import Path

from shift_dreamer.benchmark.schedule import abrupt_schedule
from shift_dreamer.detector import DetectorConfig
from tools.run_checkpointed_detector import resolve_checkpoint_dir
from tools.run_detector_shift import detector_shift_config


def test_eval_only_detector_config_records_checkpoint_protocol() -> None:
    config = detector_shift_config(
        "dmc_cartpole_swingup",
        2,
        10000,
        abrupt_schedule("mass", 7000, 1.5),
        DetectorConfig(),
        script="eval_only",
        from_checkpoint=Path("pretrain/ckpt/step"),
    )

    assert config["script"] == "eval_only"
    assert config["from_checkpoint"] == "pretrain/ckpt/step"


def test_resolve_checkpoint_dir_expands_latest_pointer(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "ckpt"
    checkpoint_root.mkdir()
    actual = checkpoint_root / "step-5000"
    actual.mkdir()
    (checkpoint_root / "latest").write_text("step-5000\n", encoding="utf-8")

    assert resolve_checkpoint_dir(checkpoint_root / "latest") == actual


def test_checkpointed_protocol_rejects_schedule_outside_eval_window() -> None:
    from tools.run_checkpointed_detector import _validate_eval_window

    try:
        _validate_eval_window(5, abrupt_schedule("mass", 100, 1.5))
    except ValueError as error:
        assert "eval_steps" in str(error)
    else:
        raise AssertionError("schedule outside eval window must be rejected")

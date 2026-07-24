import json
from pathlib import Path

import pytest

from tools.evaluate_cross_seed_pooled_reference import (
    SeedArtifact,
    build_loso_banks,
    evaluate_loso_artifacts,
)


def _record(seed: int, index: int, shifted: bool = False) -> dict[str, object]:
    value = float(seed)
    if shifted and index >= 300:
        value += 10.0
    logits = [[value, 1.0], [1.0, value]]
    return {
        "schema_version": 2,
        "step": seed * 10_000 + index,
        "reset": False,
        "posterior_deter": [value, value],
        "action": [0.0],
        "prior_deter_next": [value, value],
        "posterior_deter_next": [value, value],
        "prior_logits_next": logits,
        "posterior_logits_next": logits,
        "physics_error": abs(value),
    }


def _write(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def _artifacts(tmp_path: Path) -> tuple[SeedArtifact, ...]:
    artifacts = []
    for seed in (0, 1, 2):
        stationary = tmp_path / f"seed{seed}" / "stationary.jsonl"
        shifted = tmp_path / f"seed{seed}" / "shift.jsonl"
        _write(stationary, [_record(seed, index) for index in range(400)])
        _write(
            shifted,
            [_record(seed, index, shifted=True) for index in range(400)],
        )
        artifacts.append(SeedArtifact(seed, stationary, shifted))
    return tuple(artifacts)


def test_build_loso_banks_excludes_held_out_seed(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)

    train, calibration, held_out = build_loso_banks(artifacts, held_out_seed=1)

    assert held_out.seed == 1
    assert len(train) == 200
    assert len(calibration) == 200
    assert {record.step // 10_000 for record in train} == {0, 2}
    assert {record.step // 10_000 for record in calibration} == {0, 2}


def test_build_loso_banks_rejects_duplicate_paths(tmp_path: Path) -> None:
    artifacts = list(_artifacts(tmp_path))
    artifacts[1] = SeedArtifact(
        1,
        artifacts[0].stationary_path,
        artifacts[1].shift_path,
    )

    with pytest.raises(ValueError, match="artifact paths must be unique"):
        build_loso_banks(artifacts, held_out_seed=1)

def test_evaluate_loso_artifacts_reports_metrics_deterministically(
    tmp_path: Path,
) -> None:
    artifacts = _artifacts(tmp_path)

    first = evaluate_loso_artifacts(artifacts, shift_step=300)
    second = evaluate_loso_artifacts(artifacts, shift_step=300)

    assert len(first["seed_reports"]) == 3
    for seed_report in first["seed_reports"]:
        shift = seed_report["shift"]
        control = seed_report["stationary_control"]
        assert "channel_auroc" in shift
        assert "false_alarm_rate_per_10k" in shift
        assert "first_detection_delay" in shift
        assert "passes_latent_gate" in shift
        assert "false_alarm_rate_per_10k" in control
        assert "passes_latent_gate" in control
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

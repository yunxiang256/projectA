import json
from pathlib import Path

import pytest

from shift_dreamer.latent_transition import (
    LatentTransitionRecord,
    load_latent_records,
    transition_residual,
)


def _record(step: int = 0) -> dict[str, object]:
    return {
        "step": step,
        "reset": False,
        "posterior": [0.1, 0.2],
        "action": [0.3],
        "prior_next": [0.4, 0.5],
        "posterior_next": [0.7, 0.3],
    }


def _write(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_loader_and_residual_are_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "latent.jsonl"
    _write(path, [_record(0), _record(1)])

    records = load_latent_records(path)

    assert isinstance(records[0], LatentTransitionRecord)
    assert transition_residual(records[0]) == pytest.approx((0.3, -0.2))


def test_loader_rejects_oracle_metadata(tmp_path: Path) -> None:
    path = tmp_path / "latent.jsonl"
    record = _record()
    record["schedule"] = "abrupt"
    _write(path, [record])

    with pytest.raises(ValueError, match="forbidden"):
        load_latent_records(path)


def test_loader_rejects_dimension_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "latent.jsonl"
    record = _record()
    record["posterior_next"] = [0.7]
    _write(path, [record])

    with pytest.raises(ValueError, match="dimensions"):
        load_latent_records(path)


def test_loader_requires_strictly_monotonic_steps(tmp_path: Path) -> None:
    path = tmp_path / "latent.jsonl"
    _write(path, [_record(2), _record(2)])

    with pytest.raises(ValueError, match="monotonic"):
        load_latent_records(path)


def test_optional_scalar_residuals_are_validated(tmp_path: Path) -> None:
    path = tmp_path / "latent.jsonl"
    record = _record()
    record["reward_error"] = "bad"
    _write(path, [record])

    with pytest.raises(ValueError, match="reward_error"):
        load_latent_records(path)

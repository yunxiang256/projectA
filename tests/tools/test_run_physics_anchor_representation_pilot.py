import json
from pathlib import Path

from tools.run_physics_anchor_representation_pilot import _split_stationary


def _record(step: int) -> dict[str, object]:
    return {
        "schema_version": 2,
        "step": step,
        "reset": False,
        "posterior_deter": [0.0, 0.0],
        "action": [0.0],
        "prior_deter_next": [0.0, 0.0],
        "posterior_deter_next": [0.0, 0.0],
        "prior_logits_next": [[0.0, 1.0], [1.0, 0.0]],
        "posterior_logits_next": [[0.0, 1.0], [1.0, 0.0]],
        "physics_error": 0.0,
    }


def test_split_stationary_creates_output_directory(tmp_path: Path) -> None:
    source = tmp_path / "stationary.jsonl"
    source.write_text(
        "\n".join(json.dumps(_record(step)) for step in range(200)) + "\n",
        encoding="utf-8",
    )

    train, calibration = _split_stationary(source, tmp_path / "split")

    assert train.is_file()
    assert calibration.is_file()
    assert len(train.read_text(encoding="utf-8").splitlines()) == 100
    assert len(calibration.read_text(encoding="utf-8").splitlines()) == 100

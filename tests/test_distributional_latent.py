import json
from pathlib import Path

import numpy as np
import pytest

from shift_dreamer.distributional_latent import (
    DistributionalLatentRecord,
    DistributionalLatentWriter,
    categorical_js_divergence,
    flatten_logits,
    load_distributional_records,
)


def _record(step: int = 0) -> dict[str, object]:
    return {
        "schema_version": 2,
        "step": step,
        "reset": False,
        "posterior_deter": [0.1, 0.2],
        "action": [0.3],
        "prior_deter_next": [0.4, 0.5],
        "posterior_deter_next": [0.7, 0.3],
        "prior_logits_next": [[0.0, 1.0], [1.0, 0.0]],
        "posterior_logits_next": [[1.0, 0.0], [0.0, 1.0]],
    }


def _write(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_writer_round_trips_distributional_record(tmp_path: Path) -> None:
    path = tmp_path / "latent-v3.jsonl"
    writer = DistributionalLatentWriter(path)
    writer.write(
        DistributionalLatentRecord(
            step=0,
            posterior_deter=(0.1, 0.2),
            action=(0.3,),
            prior_deter_next=(0.4, 0.5),
            posterior_deter_next=(0.7, 0.3),
            prior_logits_next=((0.0, 1.0), (1.0, 0.0)),
            posterior_logits_next=((1.0, 0.0), (0.0, 1.0)),
        )
    )
    writer.close()

    records = load_distributional_records(path)

    assert records[0].schema_version == 2
    assert records[0].prior_logits_next == ((0.0, 1.0), (1.0, 0.0))


def test_loader_rejects_forbidden_metadata(tmp_path: Path) -> None:
    path = tmp_path / "latent-v3.jsonl"
    record = _record()
    record["schedule"] = "abrupt"
    _write(path, [record])

    with pytest.raises(ValueError, match="forbidden"):
        load_distributional_records(path)


def test_loader_rejects_non_monotonic_steps_and_dimension_mismatch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "latent-v3.jsonl"
    _write(path, [_record(2), _record(2)])

    with pytest.raises(ValueError, match="monotonic"):
        load_distributional_records(path)

    record = _record()
    record["posterior_deter_next"] = [0.7]
    _write(path, [record])
    with pytest.raises(ValueError, match="dimensions"):
        load_distributional_records(path)


def test_flatten_logits_preserves_factor_order() -> None:
    result = flatten_logits(np.asarray([[[1.0, 2.0], [3.0, 4.0]]]))

    assert result == (1.0, 2.0, 3.0, 4.0)


def test_js_divergence_is_symmetric_and_zero_for_equal_distributions() -> None:
    equal = ((0.0, 1.0), (1.0, 0.0))
    different = ((1.0, 0.0), (0.0, 1.0))

    assert categorical_js_divergence(equal, equal) == pytest.approx(0.0)
    assert categorical_js_divergence(equal, different) == pytest.approx(
        categorical_js_divergence(different, equal)
    )
    assert categorical_js_divergence(equal, different) > 0.0


def test_writer_rejects_non_finite_values(tmp_path: Path) -> None:
    path = tmp_path / "latent-v3.jsonl"
    writer = DistributionalLatentWriter(path)

    with pytest.raises(ValueError, match="finite"):
        writer.write(
            DistributionalLatentRecord(
                step=0,
                posterior_deter=(float("nan"),),
                action=(0.3,),
                prior_deter_next=(0.4,),
                posterior_deter_next=(0.7,),
                prior_logits_next=((0.0, 1.0),),
                posterior_logits_next=((1.0, 0.0),),
            )
        )

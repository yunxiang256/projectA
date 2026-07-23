import json
from pathlib import Path

import pytest

from shift_dreamer.transition_probe import (
    TransitionProbe,
    TransitionProbeConfig,
    load_transition_records,
)


def record(
    step: int,
    state: list[float],
    action: list[float],
    next_state: list[float],
) -> dict[str, object]:
    return {
        "step": step,
        "reset": False,
        "state": state,
        "action": action,
        "next_state": next_state,
    }


def test_load_transition_records_validates_exact_schema(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.jsonl"
    path.write_text(json.dumps(record(0, [0.0], [1.0], [2.0])) + "\n", encoding="utf-8")

    loaded = load_transition_records(path)

    assert loaded[0].step == 0
    assert loaded[0].state == (0.0,)
    assert loaded[0].action == (1.0,)


def test_probe_fits_deterministic_affine_transition() -> None:
    records = tuple(
        record(i, [float(i)], [float(i % 2)], [2.0 * i + 3.0 * (i % 2) + 1.0])
        for i in range(8)
    )
    probe = TransitionProbe(TransitionProbeConfig(ridge=1e-8))

    probe.fit(records)

    assert probe.score(record(9, [9.0], [1.0], [22.0])) < 1e-8


def test_probe_scores_shifted_transition_higher_than_stationary() -> None:
    records = tuple(
        record(i, [float(i), 1.0], [0.5], [float(i + 1), 1.5])
        for i in range(12)
    )
    probe = TransitionProbe()
    probe.fit(records)

    normal = probe.score(record(10, [10.0, 1.0], [0.5], [11.0, 1.5]))
    shifted = probe.score(record(11, [11.0, 1.0], [0.5], [20.0, -2.0]))

    assert normal < 1.0
    assert shifted > normal * 100.0


def test_probe_uses_scale_floor_for_zero_residual_dimension() -> None:
    records = tuple(
        record(i, [float(i)], [0.0], [float(i + 1)])
        for i in range(4)
    )
    probe = TransitionProbe(TransitionProbeConfig(scale_floor=0.25))
    probe.fit(records)

    assert probe.score(record(5, [5.0], [0.0], [5.5])) == pytest.approx(4.0, rel=1e-3)


def test_loader_rejects_non_monotonic_oracle_free_records(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(item)
            for item in (
                record(1, [0.0], [0.0], [1.0]),
                record(1, [1.0], [0.0], [2.0]),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="monotonic"):
        load_transition_records(path)

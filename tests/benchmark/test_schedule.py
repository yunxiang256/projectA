import math

import pytest

from shift_dreamer.benchmark.schedule import (
    abrupt_schedule,
    gradual_schedule,
    recurring_schedule,
    schedule_digest,
)


def test_abrupt_schedule_changes_once_at_exact_step() -> None:
    schedule = abrupt_schedule("mass", shift_step=1000, scale=1.5)

    assert schedule.state(999).scale == 1.0
    assert schedule.state(999).boundary is False
    assert schedule.state(1000).scale == 1.5
    assert schedule.state(1000).boundary is True
    assert schedule.state(1001).regime_id == 1


def test_gradual_schedule_is_linear_and_boundary_marked_once() -> None:
    schedule = gradual_schedule(
        "mass", start_step=750, end_step=1250, scale=1.5
    )

    assert schedule.state(749).scale == 1.0
    assert schedule.state(750).scale == 1.0
    assert schedule.state(750).boundary is True
    assert schedule.state(1000).scale == 1.25
    assert schedule.state(1250).scale == 1.5
    assert schedule.state(1250).boundary is False
    assert schedule.state(1251).scale == 1.5
    assert schedule.state(1251).boundary is False


def test_recurring_schedule_reuses_regime_identity() -> None:
    schedule = recurring_schedule(
        "friction", first_step=500, second_step=1000, scale=0.6
    )

    assert [schedule.state(step).regime_id for step in (0, 500, 1000)] == [
        0,
        1,
        0,
    ]
    assert schedule.state(1000).boundary is True


def test_schedule_digest_is_stable() -> None:
    left = abrupt_schedule("mass", 1000, 1.5)
    right = abrupt_schedule("mass", 1000, 1.5)

    assert schedule_digest(left) == schedule_digest(right)
    assert len(schedule_digest(left)) == 12


@pytest.mark.parametrize("step", [-1, -100])
def test_state_rejects_negative_steps(step: int) -> None:
    with pytest.raises(ValueError, match="step must be non-negative"):
        abrupt_schedule("mass", 10, 1.5).state(step)


@pytest.mark.parametrize("scale", [0.0, -1.0, math.inf, math.nan])
def test_schedule_rejects_invalid_scales(scale: float) -> None:
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        abrupt_schedule("mass", 10, scale)


def test_schedule_rejects_unsupported_factor() -> None:
    with pytest.raises(ValueError, match="unsupported shift factor"):
        abrupt_schedule("temperature", 10, 1.5)


def test_gradual_schedule_rejects_unordered_steps() -> None:
    with pytest.raises(ValueError, match="end_step must be greater"):
        gradual_schedule("mass", start_step=10, end_step=10, scale=1.5)


def test_factory_transition_steps_must_follow_baseline_step() -> None:
    with pytest.raises(ValueError, match="shift_step must be positive"):
        abrupt_schedule("mass", shift_step=0, scale=1.5)
    with pytest.raises(ValueError, match="start_step must be positive"):
        gradual_schedule("mass", start_step=0, end_step=10, scale=1.5)
    with pytest.raises(ValueError, match="first_step must be positive"):
        recurring_schedule("mass", first_step=0, second_step=10, scale=1.5)

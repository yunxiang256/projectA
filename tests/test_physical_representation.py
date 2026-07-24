import pytest

from shift_dreamer.physical_representation import (
    derive_target,
    validate_adjacent,
)
from shift_dreamer.transition_probe import TransitionRecord


def record(
    step: int,
    state: tuple[float, ...],
    next_state: tuple[float, ...],
) -> TransitionRecord:
    return TransitionRecord(
        step=step, state=state, action=(0.25,), next_state=next_state
    )


def test_delta_and_position_velocity_channels() -> None:
    current = record(1, (1.0, 2.0, 0.5, -1.0), (1.5, 1.0, 0.8, -0.5))

    assert derive_target(current, "delta") == pytest.approx((0.5, -1.0, 0.3, 0.5))
    assert derive_target(current, "position_delta") == pytest.approx((0.5, -1.0))
    assert derive_target(current, "velocity_delta") == pytest.approx((0.3, 0.5))


def test_second_difference_requires_adjacent_previous_record() -> None:
    previous = record(4, (0.0, 1.0, 0.1, 0.2), (0.2, 1.2, 0.2, 0.4))
    current = record(5, (0.2, 1.2, 0.2, 0.4), (0.5, 1.5, 0.6, 0.7))

    validate_adjacent(previous, current)
    assert derive_target(current, "second_difference", previous) == pytest.approx(
        (0.3, 0.1)
    )


def test_second_difference_rejects_step_gap() -> None:
    previous = record(4, (0.0, 1.0, 0.1, 0.2), (0.2, 1.2, 0.2, 0.4))
    current = record(6, (0.2, 1.2, 0.2, 0.4), (0.5, 1.5, 0.6, 0.7))

    with pytest.raises(ValueError, match="adjacent"):
        validate_adjacent(previous, current)


def test_velocity_modes_reject_odd_state_dimension() -> None:
    current = record(1, (1.0, 2.0, 3.0), (1.5, 2.0, 3.5))

    with pytest.raises(ValueError, match="explicit"):
        derive_target(current, "velocity_delta")


def test_velocity_modes_accept_explicit_odd_dimension_layout() -> None:
    current = record(1, (1.0, 2.0, 3.0), (1.5, 2.0, 3.5))

    assert derive_target(current, "velocity_delta", velocity_dim=1) == pytest.approx(
        (0.5,)
    )


def test_unknown_mode_is_rejected() -> None:
    current = record(1, (1.0, 2.0), (1.5, 2.5))

    with pytest.raises(ValueError, match="mode"):
        derive_target(current, "unknown")

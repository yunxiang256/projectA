"""Oracle-free physical transition representations."""

from __future__ import annotations

from typing import Literal

import numpy as np

from shift_dreamer.transition_probe import TransitionRecord

RepresentationMode = Literal[
    "delta", "velocity_delta", "position_delta", "second_difference"
]
_MODES = frozenset({"delta", "velocity_delta", "position_delta", "second_difference"})


def _state_arrays(record: TransitionRecord) -> tuple[np.ndarray, np.ndarray]:
    state = np.asarray(record.state, dtype=np.float64)
    next_state = np.asarray(record.next_state, dtype=np.float64)
    if state.ndim != 1 or next_state.ndim != 1 or len(state) == 0:
        raise ValueError("state vectors must be non-empty one-dimensional arrays")
    if state.shape != next_state.shape:
        raise ValueError("state dimensions must match")
    if not np.isfinite(state).all() or not np.isfinite(next_state).all():
        raise ValueError("state vectors must contain finite values")
    return state, next_state


def _velocity_delta(
    record: TransitionRecord, velocity_dim: int | None = None
) -> np.ndarray:
    state, next_state = _state_arrays(record)
    if velocity_dim is None and len(state) % 2:
        raise ValueError("odd state dimensions require an explicit velocity_dim")
    width = velocity_dim if velocity_dim is not None else len(state) // 2
    if width <= 0 or width >= len(state):
        raise ValueError(
            "velocity_dim must be positive and smaller than state dimension"
        )
    return next_state[-width:] - state[-width:]


def validate_adjacent(previous: TransitionRecord, current: TransitionRecord) -> None:
    """Validate that two records describe consecutive transitions."""

    if current.step != previous.step + 1:
        raise ValueError("records must be adjacent")
    previous_state, previous_next = _state_arrays(previous)
    current_state, _ = _state_arrays(current)
    if previous_state.shape != current_state.shape:
        raise ValueError("adjacent records must have matching state dimensions")
    if not np.allclose(previous_next, current_state, rtol=0.0, atol=1e-6):
        raise ValueError("adjacent records must share the transition boundary")


def derive_target(
    record: TransitionRecord,
    mode: RepresentationMode | str,
    previous: TransitionRecord | None = None,
    velocity_dim: int | None = None,
) -> tuple[float, ...]:
    """Derive a deterministic physical target without oracle metadata."""

    if mode not in _MODES:
        raise ValueError(f"unknown representation mode: {mode}")
    state, next_state = _state_arrays(record)
    delta = next_state - state
    if mode == "delta":
        target = delta
    elif mode == "position_delta":
        width = velocity_dim if velocity_dim is not None else len(state) // 2
        if velocity_dim is None and len(state) % 2:
            raise ValueError("odd state dimensions require an explicit velocity_dim")
        if width <= 0 or width >= len(state):
            raise ValueError(
                "velocity_dim must be positive and smaller than state dimension"
            )
        target = delta[:-width]
    elif mode == "velocity_delta":
        target = _velocity_delta(record, velocity_dim)
    else:
        if previous is None:
            raise ValueError("second_difference requires a previous record")
        validate_adjacent(previous, record)
        target = _velocity_delta(record, velocity_dim) - _velocity_delta(
            previous, velocity_dim
        )
    if not np.isfinite(target).all():
        raise ValueError("derived target must contain finite values")
    return tuple(float(value) for value in target)

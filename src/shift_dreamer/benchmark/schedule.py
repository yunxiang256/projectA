"""Immutable, step-indexed dynamics-shift schedules."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

ShiftFactor = Literal["mass", "friction", "gravity", "actuator_gain"]
Interpolation = Literal["step", "linear"]

SUPPORTED_FACTORS = frozenset({"mass", "friction", "gravity", "actuator_gain"})


def _validate_factor(factor: str) -> None:
    if factor not in SUPPORTED_FACTORS:
        raise ValueError(f"unsupported shift factor: {factor}")


def _validate_scale(scale: float) -> None:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive: {scale}")


@dataclass(frozen=True)
class ShiftSegment:
    start_step: int
    end_step: int | None
    factor: ShiftFactor
    start_scale: float
    end_scale: float
    regime_id: int
    interpolation: Interpolation = "step"

    def __post_init__(self) -> None:
        if self.start_step < 0:
            raise ValueError("start_step must be non-negative")
        if self.end_step is not None and self.end_step < self.start_step:
            raise ValueError("end_step must not precede start_step")
        _validate_factor(self.factor)
        _validate_scale(self.start_scale)
        _validate_scale(self.end_scale)
        if self.interpolation not in {"step", "linear"}:
            raise ValueError(f"unsupported interpolation: {self.interpolation}")
        if self.interpolation == "linear" and self.end_step is None:
            raise ValueError("linear segments require an end_step")

    def scale_at(self, step: int) -> float:
        if self.interpolation == "step" or self.end_step == self.start_step:
            return self.start_scale
        assert self.end_step is not None
        progress = (step - self.start_step) / (self.end_step - self.start_step)
        return self.start_scale + progress * (self.end_scale - self.start_scale)


@dataclass(frozen=True)
class ShiftState:
    step: int
    regime_id: int
    factor: ShiftFactor
    scale: float
    boundary: bool


@dataclass(frozen=True)
class ShiftSchedule:
    name: str
    segments: tuple[ShiftSegment, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("schedule name must not be empty")
        if not self.segments:
            raise ValueError("schedule must contain at least one segment")
        if self.segments[0].start_step != 0:
            raise ValueError("schedule must start at step 0")
        for previous, current in zip(
            self.segments, self.segments[1:], strict=False
        ):
            if previous.end_step is None:
                raise ValueError("only the final segment may be unbounded")
            if current.start_step != previous.end_step + 1:
                raise ValueError("schedule segments must be contiguous")
            if current.factor != previous.factor:
                raise ValueError("all schedule segments must use one factor")
        if self.segments[-1].end_step is not None:
            raise ValueError("final schedule segment must be unbounded")

    def state(self, step: int) -> ShiftState:
        if step < 0:
            raise ValueError("step must be non-negative")
        for index, segment in enumerate(self.segments):
            if segment.end_step is None or step <= segment.end_step:
                previous_regime = (
                    self.segments[index - 1].regime_id if index else None
                )
                return ShiftState(
                    step=step,
                    regime_id=segment.regime_id,
                    factor=segment.factor,
                    scale=segment.scale_at(step),
                    boundary=(
                        segment.start_step > 0
                        and step == segment.start_step
                        and segment.regime_id != previous_regime
                    ),
                )
        raise AssertionError("validated schedules always contain an unbounded segment")

    def to_config(self) -> dict[str, object]:
        return {
            "name": self.name,
            "segments": [asdict(segment) for segment in self.segments],
        }


def abrupt_schedule(
    factor: ShiftFactor,
    shift_step: int,
    scale: float,
) -> ShiftSchedule:
    _validate_factor(factor)
    _validate_scale(scale)
    if shift_step <= 0:
        raise ValueError("shift_step must be positive")
    return ShiftSchedule(
        name=f"abrupt-{factor}-{shift_step}-{scale:g}",
        segments=(
            ShiftSegment(0, shift_step - 1, factor, 1.0, 1.0, 0),
            ShiftSegment(shift_step, None, factor, scale, scale, 1),
        ),
    )


def gradual_schedule(
    factor: ShiftFactor,
    start_step: int,
    end_step: int,
    scale: float,
) -> ShiftSchedule:
    _validate_factor(factor)
    _validate_scale(scale)
    if start_step <= 0:
        raise ValueError("start_step must be positive")
    if end_step <= start_step:
        raise ValueError("end_step must be greater than start_step")
    return ShiftSchedule(
        name=f"gradual-{factor}-{start_step}-{end_step}-{scale:g}",
        segments=(
            ShiftSegment(0, start_step - 1, factor, 1.0, 1.0, 0),
            ShiftSegment(
                start_step,
                end_step,
                factor,
                1.0,
                scale,
                1,
                "linear",
            ),
            ShiftSegment(end_step + 1, None, factor, scale, scale, 1),
        ),
    )


def recurring_schedule(
    factor: ShiftFactor,
    first_step: int,
    second_step: int,
    scale: float,
) -> ShiftSchedule:
    _validate_factor(factor)
    _validate_scale(scale)
    if first_step <= 0:
        raise ValueError("first_step must be positive")
    if second_step <= first_step:
        raise ValueError("second_step must be greater than first_step")
    return ShiftSchedule(
        name=f"recurring-{factor}-{first_step}-{second_step}-{scale:g}",
        segments=(
            ShiftSegment(0, first_step - 1, factor, 1.0, 1.0, 0),
            ShiftSegment(first_step, second_step - 1, factor, scale, scale, 1),
            ShiftSegment(second_step, None, factor, 1.0, 1.0, 0),
        ),
    )


def schedule_digest(schedule: ShiftSchedule) -> str:
    payload = json.dumps(
        schedule.to_config(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def schedule_from_config(config: Mapping[str, Any]) -> ShiftSchedule:
    name = config.get("name")
    segments = config.get("segments")
    if not isinstance(name, str) or not isinstance(segments, list):
        raise ValueError("invalid shift schedule configuration")
    try:
        parsed = tuple(
            ShiftSegment(**segment)
            for segment in segments
            if isinstance(segment, dict)
        )
    except (TypeError, ValueError) as error:
        raise ValueError("invalid shift schedule configuration") from error
    if len(parsed) != len(segments):
        raise ValueError("invalid shift schedule configuration")
    return ShiftSchedule(name=name, segments=parsed)

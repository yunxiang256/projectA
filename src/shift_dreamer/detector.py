"""Multi-channel Page-CUSUM detector for world-model residuals."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

CHANNELS = ("dynamics", "observation", "reward")


@dataclass(frozen=True)
class DetectorConfig:
    warmup_steps: int = 100
    threshold: float = 8.0
    drift: float = 0.5
    min_dwell: int = 50
    cooldown: int = 100
    hysteresis: float = 0.5

    def __post_init__(self) -> None:
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if not math.isfinite(self.drift) or self.drift < 0:
            raise ValueError("drift must be finite and non-negative")
        if self.min_dwell <= 0 or self.cooldown < 0:
            raise ValueError("dwell and cooldown values are invalid")
        if not 0 < self.hysteresis < 1:
            raise ValueError("hysteresis must be between zero and one")


@dataclass(frozen=True)
class DetectorEvent:
    step: int
    change_probability: float
    dominant_channel: str
    boundary: bool
    diagnostics: dict[str, float]


@dataclass
class _ChannelState:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    cusum: float = 0.0

    @property
    def scale(self) -> float:
        if self.count < 2:
            return 1e-3
        return max(math.sqrt(self.m2 / (self.count - 1)), 1e-3)

    def update_reference(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)


class MultiChannelCUSUM:
    def __init__(
        self,
        config: DetectorConfig | None = None,
    ) -> None:
        self.config = config or DetectorConfig()
        self._channels = {channel: _ChannelState() for channel in CHANNELS}
        self._last_step = -1
        self._last_boundary = -self.config.cooldown
        self._armed = True
        self._stable_count = 0
        self._rebaseline_values = {
            channel: deque(maxlen=self.config.min_dwell) for channel in CHANNELS
        }

    def reset(self) -> None:
        self._channels = {channel: _ChannelState() for channel in CHANNELS}
        self._last_step = -1
        self._last_boundary = -self.config.cooldown
        self._armed = True
        self._stable_count = 0
        self._rebaseline_values = {
            channel: deque(maxlen=self.config.min_dwell) for channel in CHANNELS
        }

    def update(self, residuals: Mapping[str, float], step: int) -> DetectorEvent:
        self._validate_input(residuals, step)
        self._last_step = step
        zscores = {
            channel: max(
                0.0,
                (residuals[channel] - self._channels[channel].mean)
                / self._channels[channel].scale,
            )
            for channel in CHANNELS
        }
        if step < self.config.warmup_steps:
            for channel in CHANNELS:
                self._channels[channel].update_reference(residuals[channel])
            zscores = {channel: 0.0 for channel in CHANNELS}
        elif self._armed:
            for channel in CHANNELS:
                state = self._channels[channel]
                state.cusum = max(
                    0.0,
                    state.cusum + zscores[channel] - self.config.drift,
                )
                if state.cusum < self.config.threshold:
                    state.update_reference(residuals[channel])
        else:
            for channel in CHANNELS:
                self._channels[channel].update_reference(residuals[channel])
                self._rebaseline_values[channel].append(residuals[channel])
            stable = max(zscores.values()) <= (
                self.config.threshold * self.config.hysteresis
            )
            self._stable_count = self._stable_count + 1 if stable else 0
            rebaseline_period = self.config.cooldown + self.config.warmup_steps
            if (
                self._stable_count >= self.config.min_dwell
                and step - self._last_boundary >= rebaseline_period
            ):
                self._channels = {
                    channel: self._reference_from(
                        self._rebaseline_values[channel]
                    )
                    for channel in CHANNELS
                }
                self._armed = True
                self._stable_count = 0

        scores = {channel: self._channels[channel].cusum for channel in CHANNELS}
        max_score = max(scores.values())
        can_alarm = (
            self._armed
            and step >= self.config.warmup_steps
            and step - self._last_boundary >= self.config.min_dwell
        )
        boundary = can_alarm and max_score >= self.config.threshold
        if boundary:
            self._last_boundary = step
            self._armed = False
            self._stable_count = 0
            self._channels = {channel: _ChannelState() for channel in CHANNELS}
            for values in self._rebaseline_values.values():
                values.clear()
        probability = self._sigmoid(max_score - self.config.threshold)
        diagnostics = {
            **{f"{channel}/z": zscores[channel] for channel in CHANNELS},
            **{f"{channel}/cusum": scores[channel] for channel in CHANNELS},
            "armed": float(self._armed),
            "cooldown_remaining": float(
                max(0, self.config.cooldown - (step - self._last_boundary))
            ),
        }
        return DetectorEvent(
            step=step,
            change_probability=probability,
            dominant_channel=self._dominant_channel(scores),
            boundary=boundary,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exponential = math.exp(value)
        return exponential / (1.0 + exponential)

    @staticmethod
    def _reference_from(values: deque[float]) -> _ChannelState:
        state = _ChannelState()
        for value in values:
            state.update_reference(value)
        return state

    @staticmethod
    def _dominant_channel(scores: Mapping[str, float]) -> str:
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if ordered[0][1] <= 1e-9:
            return "mixed"
        if len(ordered) > 1 and ordered[1][1] >= ordered[0][1] * 0.9:
            return "mixed"
        return ordered[0][0]

    def _validate_input(self, residuals: Mapping[str, float], step: int) -> None:
        if set(residuals) != set(CHANNELS):
            raise ValueError(f"residual channels must be exactly {CHANNELS}")
        if step < 0 or step <= self._last_step:
            raise ValueError("step must be strictly increasing and non-negative")
        for value in residuals.values():
            if not math.isfinite(value):
                raise ValueError(f"residual must be finite: {value}")

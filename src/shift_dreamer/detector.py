"""Multi-channel Page-CUSUM detector for world-model residuals."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

CHANNELS = ("dynamics", "observation", "reward")
LEGACY_CONFIG_FIELDS = (
    "warmup_steps",
    "threshold",
    "drift",
    "min_dwell",
    "cooldown",
    "hysteresis",
    "min_zscore",
    "persistence",
    "two_sided",
)
SLOW_CONFIG_FIELDS = (
    "slow_enabled",
    "slow_window",
    "slow_threshold",
    "slow_drift",
    "slow_min_zscore",
    "slow_persistence",
)
CONFIG_FIELDS = LEGACY_CONFIG_FIELDS + SLOW_CONFIG_FIELDS
CURRENT_CHANNEL_STATE_FIELDS = ("count", "mean", "m2", "cusum_pos", "cusum_neg")
CHANNEL_STATE_FIELDS = CURRENT_CHANNEL_STATE_FIELDS + (
    "slow_ewma",
    "slow_pos",
    "slow_neg",
    "slow_initialized",
)
LEGACY_CHANNEL_STATE_FIELDS = ("count", "mean", "m2", "cusum")
STATE_FIELDS = (
    "version",
    "config",
    "channels",
    "last_step",
    "last_boundary",
    "armed",
    "stable_count",
    "alarm_streak",
    "rebaseline_values",
)
STATE_VERSION = 4


@dataclass(frozen=True)
class DetectorConfig:
    warmup_steps: int = 5000
    threshold: float = 8.0
    drift: float = 0.5
    min_dwell: int = 1000
    cooldown: int = 5000
    hysteresis: float = 0.5
    min_zscore: float = 2.0
    persistence: int = 3
    two_sided: bool = False
    slow_enabled: bool = False
    slow_window: int = 32
    slow_threshold: float = 8.0
    slow_drift: float = 0.1
    slow_min_zscore: float = 0.25
    slow_persistence: int = 3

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
        if not math.isfinite(self.min_zscore) or self.min_zscore < 0:
            raise ValueError("min_zscore must be finite and non-negative")
        if self.persistence <= 0:
            raise ValueError("persistence must be positive")
        if not isinstance(self.two_sided, bool):
            raise ValueError("two_sided must be boolean")
        if not isinstance(self.slow_enabled, bool):
            raise ValueError("slow_enabled must be boolean")
        if self.slow_window <= 0:
            raise ValueError("slow_window must be positive")
        if not math.isfinite(self.slow_threshold) or self.slow_threshold <= 0:
            raise ValueError("slow_threshold must be finite and positive")
        if not math.isfinite(self.slow_drift) or self.slow_drift < 0:
            raise ValueError("slow_drift must be finite and non-negative")
        if not math.isfinite(self.slow_min_zscore) or self.slow_min_zscore < 0:
            raise ValueError("slow_min_zscore must be finite and non-negative")
        if self.slow_persistence <= 0:
            raise ValueError("slow_persistence must be positive")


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
    cusum_pos: float = 0.0
    cusum_neg: float = 0.0
    slow_ewma: float = 0.0
    slow_pos: float = 0.0
    slow_neg: float = 0.0
    slow_initialized: bool = False

    @property
    def cusum(self) -> float:
        return max(self.cusum_pos, self.cusum_neg)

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
        self._alarm_streak = 0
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

    def state_dict(self) -> dict[str, object]:
        base_config = {
            "warmup_steps": self.config.warmup_steps,
            "threshold": self.config.threshold,
            "drift": self.config.drift,
            "min_dwell": self.config.min_dwell,
            "cooldown": self.config.cooldown,
            "hysteresis": self.config.hysteresis,
            "min_zscore": self.config.min_zscore,
            "persistence": self.config.persistence,
            "two_sided": self.config.two_sided,
        }
        channels = {
            channel: {
                "count": channel_state.count,
                "mean": channel_state.mean,
                "m2": channel_state.m2,
                "cusum_pos": channel_state.cusum_pos,
                "cusum_neg": channel_state.cusum_neg,
            }
            for channel, channel_state in self._channels.items()
        }
        version = STATE_VERSION - 1
        if self.config.slow_enabled:
            base_config.update(
                {
                    "slow_enabled": self.config.slow_enabled,
                    "slow_window": self.config.slow_window,
                    "slow_threshold": self.config.slow_threshold,
                    "slow_drift": self.config.slow_drift,
                    "slow_min_zscore": self.config.slow_min_zscore,
                    "slow_persistence": self.config.slow_persistence,
                }
            )
            for channel, channel_state in self._channels.items():
                channels[channel].update(
                    {
                        "slow_ewma": channel_state.slow_ewma,
                        "slow_pos": channel_state.slow_pos,
                        "slow_neg": channel_state.slow_neg,
                        "slow_initialized": channel_state.slow_initialized,
                    }
                )
            version = STATE_VERSION
        return {
            "version": version,
            "config": base_config,
            "channels": channels,
            "last_step": self._last_step,
            "last_boundary": self._last_boundary,
            "armed": self._armed,
            "stable_count": self._stable_count,
            "alarm_streak": self._alarm_streak,
            "rebaseline_values": {
                channel: list(values)
                for channel, values in self._rebaseline_values.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self._require_exact_keys(state, STATE_FIELDS, "detector state")
        version = self._require_int(state["version"], "detector state version")
        if version not in {2, STATE_VERSION - 1, STATE_VERSION}:
            raise ValueError("detector state version")

        config = self._parse_config(state["config"], version)
        if config != self.config:
            raise ValueError("detector state config")

        channels = self._parse_channels(state["channels"], version)
        last_step = self._require_int(
            state["last_step"], "detector state last_step", minimum=-1
        )
        last_boundary = self._require_int(
            state["last_boundary"], "detector state last_boundary"
        )
        armed = self._require_bool(state["armed"], "detector state armed")
        stable_count = self._require_int(
            state["stable_count"], "detector state stable_count", minimum=0
        )
        alarm_streak = self._require_int(
            state["alarm_streak"], "detector state alarm_streak", minimum=0
        )
        rebaseline_values = self._parse_rebaseline_values(state["rebaseline_values"])

        self._channels = channels
        self._last_step = last_step
        self._last_boundary = last_boundary
        self._armed = armed
        self._stable_count = stable_count
        self._alarm_streak = alarm_streak
        self._rebaseline_values = rebaseline_values

    def update(self, residuals: Mapping[str, float], step: int) -> DetectorEvent:
        self._validate_input(residuals, step)
        self._last_step = step
        post_warmup_guard = self.config.slow_enabled and (
            self.config.warmup_steps
            <= step
            < self.config.warmup_steps + self.config.min_dwell
        )
        if (
            self.config.slow_enabled
            and step == self.config.warmup_steps + self.config.min_dwell
        ):
            self._channels = {
                channel: self._reference_from(self._rebaseline_values[channel])
                for channel in CHANNELS
            }
            for values in self._rebaseline_values.values():
                values.clear()
        signed_zscores = {
            channel: (residuals[channel] - self._channels[channel].mean)
            / self._channels[channel].scale
            for channel in CHANNELS
        }
        zscores = (
            signed_zscores
            if self.config.two_sided
            else {channel: max(0.0, value) for channel, value in signed_zscores.items()}
        )
        slow_zscores = {channel: 0.0 for channel in CHANNELS}
        if step < self.config.warmup_steps:
            self._alarm_streak = 0
            for channel in CHANNELS:
                state = self._channels[channel]
                state.update_reference(residuals[channel])
                state.slow_ewma = 0.0
                state.slow_pos = 0.0
                state.slow_neg = 0.0
                state.slow_initialized = False
            zscores = {channel: 0.0 for channel in CHANNELS}
        elif self._armed:
            alpha = 2.0 / (self.config.slow_window + 1.0)
            for channel in CHANNELS:
                state = self._channels[channel]
                positive = max(0.0, zscores[channel])
                negative = max(0.0, -zscores[channel]) if self.config.two_sided else 0.0
                if post_warmup_guard:
                    state.cusum_pos = 0.0
                    state.cusum_neg = 0.0
                    state.slow_ewma = 0.0
                    state.slow_pos = 0.0
                    state.slow_neg = 0.0
                    state.slow_initialized = False
                    self._rebaseline_values[channel].append(residuals[channel])
                else:
                    state.cusum_pos = max(
                        0.0, state.cusum_pos + positive - self.config.drift
                    )
                    state.cusum_neg = max(
                        0.0, state.cusum_neg + negative - self.config.drift
                    )
                if self.config.slow_enabled and not post_warmup_guard:
                    previous = state.slow_ewma if state.slow_initialized else 0.0
                    slow_z = alpha * zscores[channel] + (1.0 - alpha) * previous
                    state.slow_ewma = slow_z
                    state.slow_initialized = True
                    slow_zscores[channel] = slow_z
                    state.slow_pos = max(
                        0.0,
                        state.slow_pos + max(0.0, slow_z) - self.config.slow_drift,
                    )
                    state.slow_neg = max(
                        0.0,
                        state.slow_neg + max(0.0, -slow_z) - self.config.slow_drift,
                    )
                fast_high = state.cusum >= self.config.threshold
                slow_high = (
                    self.config.slow_enabled
                    and max(state.slow_pos, state.slow_neg)
                    >= self.config.slow_threshold
                )
                if (
                    not post_warmup_guard
                    and not self.config.slow_enabled
                    and not fast_high
                    and not slow_high
                ):
                    state.update_reference(residuals[channel])
        else:
            self._alarm_streak = 0
            for channel in CHANNELS:
                state = self._channels[channel]
                state.update_reference(residuals[channel])
                state.slow_ewma = 0.0
                state.slow_pos = 0.0
                state.slow_neg = 0.0
                state.slow_initialized = False
                self._rebaseline_values[channel].append(residuals[channel])
            stable_score = (
                max(abs(value) for value in zscores.values())
                if self.config.two_sided
                else max(zscores.values())
            )
            stable = stable_score <= self.config.threshold * self.config.hysteresis
            self._stable_count = self._stable_count + 1 if stable else 0
            rebaseline_period = self.config.cooldown + self.config.warmup_steps
            if (
                self._stable_count >= self.config.min_dwell
                and step - self._last_boundary >= rebaseline_period
            ):
                self._channels = {
                    channel: self._reference_from(self._rebaseline_values[channel])
                    for channel in CHANNELS
                }
                self._armed = True
                self._stable_count = 0

        fast_scores = {channel: self._channels[channel].cusum for channel in CHANNELS}
        slow_scores = {
            channel: max(
                self._channels[channel].slow_pos, self._channels[channel].slow_neg
            )
            for channel in CHANNELS
        }
        scores = {
            channel: max(fast_scores[channel], slow_scores[channel])
            for channel in CHANNELS
        }
        positive_scores = {
            channel: self._channels[channel].cusum_pos for channel in CHANNELS
        }
        negative_scores = {
            channel: self._channels[channel].cusum_neg for channel in CHANNELS
        }
        fast_max = max(fast_scores.values())
        slow_max = max(slow_scores.values()) if self.config.slow_enabled else -1.0
        slow_guard_active = post_warmup_guard
        use_slow = self.config.slow_enabled
        max_score = slow_max if use_slow else fast_max
        alarm_threshold = (
            self.config.slow_threshold if use_slow else self.config.threshold
        )
        alarm_min_zscore = (
            self.config.slow_min_zscore if use_slow else self.config.min_zscore
        )
        alarm_persistence = (
            self.config.slow_persistence if use_slow else self.config.persistence
        )
        alarm_zscore = (
            (
                max(abs(value) for value in slow_zscores.values())
                if use_slow
                else max(abs(value) for value in zscores.values())
            )
            if self.config.two_sided
            else (max(slow_zscores.values()) if use_slow else max(zscores.values()))
        )
        can_alarm = (
            self._armed
            and not slow_guard_active
            and step >= self.config.warmup_steps
            and step - self._last_boundary >= self.config.min_dwell
        )
        alarm_candidate = (
            can_alarm
            and max_score >= alarm_threshold
            and alarm_zscore >= alarm_min_zscore
        )
        self._alarm_streak = self._alarm_streak + 1 if alarm_candidate else 0
        boundary = self._alarm_streak >= alarm_persistence
        if boundary:
            self._last_boundary = step
            self._armed = False
            self._stable_count = 0
            self._alarm_streak = 0
            self._channels = {channel: _ChannelState() for channel in CHANNELS}
            for values in self._rebaseline_values.values():
                values.clear()
        probability = self._sigmoid(max_score - alarm_threshold)
        diagnostics = {
            **{f"{channel}/z": zscores[channel] for channel in CHANNELS},
            **{f"{channel}/cusum": scores[channel] for channel in CHANNELS},
            **{
                f"{channel}/cusum_pos": positive_scores[channel] for channel in CHANNELS
            },
            **{
                f"{channel}/cusum_neg": negative_scores[channel] for channel in CHANNELS
            },
            "armed": float(self._armed),
            "cooldown_remaining": float(
                max(0, self.config.cooldown - (step - self._last_boundary))
            ),
        }
        if self.config.slow_enabled:
            diagnostics.update(
                {
                    **{
                        f"slow/{channel}/z": slow_zscores[channel]
                        for channel in CHANNELS
                    },
                    **{
                        f"slow/{channel}/cusum": slow_scores[channel]
                        for channel in CHANNELS
                    },
                    **{
                        f"slow/{channel}/cusum_pos": self._channels[channel].slow_pos
                        for channel in CHANNELS
                    },
                    **{
                        f"slow/{channel}/cusum_neg": self._channels[channel].slow_neg
                        for channel in CHANNELS
                    },
                }
            )
        return DetectorEvent(
            step=step,
            change_probability=probability,
            dominant_channel=self._dominant_channel(scores),
            boundary=boundary,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _require_exact_keys(
        value: Mapping[str, object], expected: tuple[str, ...], label: str
    ) -> None:
        if set(value) != set(expected):
            raise ValueError(label)

    @staticmethod
    def _require_mapping(value: object, label: str) -> Mapping[str, object]:
        if not isinstance(value, Mapping):
            raise ValueError(label)
        return value

    @staticmethod
    def _require_bool(value: object, label: str) -> bool:
        if not isinstance(value, bool):
            raise ValueError(label)
        return value

    @staticmethod
    def _require_int(value: object, label: str, *, minimum: int | None = None) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(label)
        if minimum is not None and value < minimum:
            raise ValueError(label)
        return value

    @staticmethod
    def _require_float(
        value: object, label: str, *, minimum: float | None = None
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(label)
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(label)
        if minimum is not None and parsed < minimum:
            raise ValueError(label)
        return parsed

    def _parse_config(self, value: object, version: int) -> DetectorConfig:
        config = self._require_mapping(value, "detector state config")
        expected = (
            CONFIG_FIELDS
            if version >= STATE_VERSION
            else (
                LEGACY_CONFIG_FIELDS
                if version >= STATE_VERSION - 1
                else LEGACY_CONFIG_FIELDS[:-1]
            )
        )
        self._require_exact_keys(config, expected, "detector state config")
        return DetectorConfig(
            warmup_steps=self._require_int(
                config["warmup_steps"], "detector state config", minimum=0
            ),
            threshold=self._require_float(
                config["threshold"], "detector state config", minimum=0.0
            ),
            drift=self._require_float(
                config["drift"], "detector state config", minimum=0.0
            ),
            min_dwell=self._require_int(
                config["min_dwell"], "detector state config", minimum=1
            ),
            cooldown=self._require_int(
                config["cooldown"], "detector state config", minimum=0
            ),
            hysteresis=self._require_float(
                config["hysteresis"], "detector state config"
            ),
            min_zscore=self._require_float(
                config["min_zscore"], "detector state config", minimum=0.0
            ),
            persistence=self._require_int(
                config["persistence"], "detector state config", minimum=1
            ),
            two_sided=(
                self._require_bool(config["two_sided"], "detector state config")
                if version >= STATE_VERSION - 1
                else False
            ),
            slow_enabled=(
                self._require_bool(config["slow_enabled"], "detector state config")
                if version >= STATE_VERSION
                else False
            ),
            slow_window=(
                self._require_int(
                    config["slow_window"], "detector state config", minimum=1
                )
                if version >= STATE_VERSION
                else 32
            ),
            slow_threshold=(
                self._require_float(
                    config["slow_threshold"], "detector state config", minimum=0.0
                )
                if version >= STATE_VERSION
                else 8.0
            ),
            slow_drift=(
                self._require_float(
                    config["slow_drift"], "detector state config", minimum=0.0
                )
                if version >= STATE_VERSION
                else 0.1
            ),
            slow_min_zscore=(
                self._require_float(
                    config["slow_min_zscore"], "detector state config", minimum=0.0
                )
                if version >= STATE_VERSION
                else 0.25
            ),
            slow_persistence=(
                self._require_int(
                    config["slow_persistence"], "detector state config", minimum=1
                )
                if version >= STATE_VERSION
                else 3
            ),
        )

    def _parse_channels(self, value: object, version: int) -> dict[str, _ChannelState]:
        channels = self._require_mapping(value, "detector state channels")
        self._require_exact_keys(channels, CHANNELS, "detector state channels")
        parsed = {}
        for channel in CHANNELS:
            channel_state = self._require_mapping(
                channels[channel], "detector state channels"
            )
            expected = (
                CHANNEL_STATE_FIELDS
                if version >= STATE_VERSION
                else CURRENT_CHANNEL_STATE_FIELDS
                if version >= STATE_VERSION - 1
                else LEGACY_CHANNEL_STATE_FIELDS
            )
            self._require_exact_keys(channel_state, expected, "detector state channels")
            parsed[channel] = _ChannelState(
                count=self._require_int(
                    channel_state["count"], "detector state channels", minimum=0
                ),
                mean=self._require_float(
                    channel_state["mean"], "detector state channels"
                ),
                m2=self._require_float(
                    channel_state["m2"], "detector state channels", minimum=0.0
                ),
                cusum_pos=self._require_float(
                    channel_state["cusum_pos"]
                    if version >= STATE_VERSION - 1
                    else channel_state["cusum"],
                    "detector state channels",
                    minimum=0.0,
                ),
                cusum_neg=(
                    self._require_float(
                        channel_state["cusum_neg"],
                        "detector state channels",
                        minimum=0.0,
                    )
                    if version >= STATE_VERSION - 1
                    else 0.0
                ),
                slow_ewma=(
                    self._require_float(
                        channel_state["slow_ewma"], "detector state channels"
                    )
                    if version >= STATE_VERSION
                    else 0.0
                ),
                slow_pos=(
                    self._require_float(
                        channel_state["slow_pos"],
                        "detector state channels",
                        minimum=0.0,
                    )
                    if version >= STATE_VERSION
                    else 0.0
                ),
                slow_neg=(
                    self._require_float(
                        channel_state["slow_neg"],
                        "detector state channels",
                        minimum=0.0,
                    )
                    if version >= STATE_VERSION
                    else 0.0
                ),
                slow_initialized=(
                    self._require_bool(
                        channel_state["slow_initialized"], "detector state channels"
                    )
                    if version >= STATE_VERSION
                    else False
                ),
            )
        return parsed

    def _parse_rebaseline_values(self, value: object) -> dict[str, deque[float]]:
        rebaseline_values = self._require_mapping(
            value, "detector state rebaseline_values"
        )
        self._require_exact_keys(
            rebaseline_values, CHANNELS, "detector state rebaseline_values"
        )
        parsed = {}
        for channel in CHANNELS:
            raw_values = rebaseline_values[channel]
            if isinstance(raw_values, str) or not isinstance(raw_values, list):
                raise ValueError("detector state rebaseline_values")
            if len(raw_values) > self.config.min_dwell:
                raise ValueError("detector state rebaseline_values")
            parsed[channel] = deque(
                (
                    self._require_float(raw_value, "detector state rebaseline_values")
                    for raw_value in raw_values
                ),
                maxlen=self.config.min_dwell,
            )
        return parsed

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

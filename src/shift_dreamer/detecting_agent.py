"""Host-side sequential detector facade for online DreamerV3 residuals."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

from shift_dreamer.detector import CHANNELS, DetectorConfig, MultiChannelCUSUM
from shift_dreamer.online_residuals import RESIDUAL_KEYS

DOMINANT_CHANNEL_CODES = {
    "mixed": 0,
    "dynamics": 1,
    "observation": 2,
    "reward": 3,
}
STATE_VERSION = 1


class DetectingAgent:
    """Decorate an upstream JAX agent with sequential host-side detection."""

    def __init__(
        self,
        agent: Any,
        config: DetectorConfig,
        event_path: Path,
    ) -> None:
        self._agent = agent
        self.config = config
        self.event_path = Path(event_path)
        self._detectors: list[MultiChannelCUSUM] = []
        self._steps: list[int] = []
        self._regimes: list[int] = []
        self._pending_state: Mapping[str, object] | None = None
        self._event_file: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._agent, name)

    def init_policy(self, batch_size: int) -> Any:
        carry = self._agent.init_policy(batch_size)
        self._initialize_detectors(batch_size)
        return carry

    def policy(self, carry: Any, obs: Mapping[str, Any], mode: str = "train"):
        carry, acts, upstream_outs = self._agent.policy(carry, obs, mode)
        first = np.asarray(obs["is_first"], dtype=bool)
        batch_size = len(first)
        if len(self._detectors) != batch_size:
            raise ValueError("detector batch size does not match policy batch")
        values = self._residual_batches(upstream_outs, batch_size)
        outputs = dict(upstream_outs)
        detector_outputs = self._empty_outputs(batch_size)
        for index in range(batch_size):
            if first[index]:
                self._fill_empty_event(detector_outputs, index)
                continue
            self._steps[index] += 1
            event = self._detectors[index].update(
                {channel: float(values[channel][index]) for channel in CHANNELS},
                self._steps[index],
            )
            if event.boundary:
                self._regimes[index] += 1
            self._fill_event(detector_outputs, index, event)
            self._write_event(index, values, event)
        outputs.update(detector_outputs)
        return carry, acts, outputs

    def save(self) -> dict[str, object]:
        if self._pending_state is not None and not self._detectors:
            detector_state = dict(self._pending_state)
        else:
            detector_state = {
                "version": STATE_VERSION,
                "steps": list(self._steps),
                "regimes": list(self._regimes),
                "detectors": [detector.state_dict() for detector in self._detectors],
            }
        return {
            "base_agent": self._agent.save(),
            "shift_detector": detector_state,
        }

    def load(self, data: Mapping[str, object], regex: str | None = None) -> None:
        if "shift_detector" not in data:
            self._agent.load(data, regex)
            self._clear_detectors()
            return
        base_agent = data.get("base_agent")
        if not isinstance(base_agent, Mapping):
            raise ValueError("base_agent checkpoint is invalid")
        self._agent.load(base_agent, regex)
        self._clear_detectors()
        if regex is None:
            state = data["shift_detector"]
            if not isinstance(state, Mapping):
                raise ValueError("shift_detector checkpoint is invalid")
            self._pending_state = state

    def close(self) -> None:
        if self._event_file is not None:
            self._event_file.close()
            self._event_file = None
        close = getattr(self._agent, "close", None)
        if close is not None:
            close()

    def _initialize_detectors(self, batch_size: int) -> None:
        if self._pending_state is None:
            self._detectors = [
                MultiChannelCUSUM(self.config) for _ in range(batch_size)
            ]
            self._steps = [-1] * batch_size
            self._regimes = [0] * batch_size
            return
        state = self._pending_state
        version = state.get("version")
        if version != STATE_VERSION:
            raise ValueError("shift_detector checkpoint version")
        raw_steps = state.get("steps")
        raw_regimes = state.get("regimes")
        raw_detectors = state.get("detectors")
        if not isinstance(raw_steps, list) or not isinstance(raw_regimes, list):
            raise ValueError("shift_detector checkpoint counters")
        if not isinstance(raw_detectors, list) or len(raw_steps) != batch_size:
            raise ValueError("shift_detector checkpoint batch size")
        if len(raw_regimes) != batch_size or len(raw_detectors) != batch_size:
            raise ValueError("shift_detector checkpoint batch size")
        detectors = [MultiChannelCUSUM(self.config) for _ in range(batch_size)]
        for detector, raw_state in zip(detectors, raw_detectors, strict=True):
            if not isinstance(raw_state, Mapping):
                raise ValueError("shift_detector checkpoint detector")
            detector.load_state_dict(raw_state)
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in raw_steps
        ):
            raise ValueError("shift_detector checkpoint counters")
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in raw_regimes
        ):
            raise ValueError("shift_detector checkpoint counters")
        self._detectors = detectors
        self._steps = list(raw_steps)
        self._regimes = list(raw_regimes)
        self._pending_state = None

    def _clear_detectors(self) -> None:
        self._detectors = []
        self._steps = []
        self._regimes = []
        self._pending_state = None

    @staticmethod
    def _residual_batches(
        outputs: Mapping[str, Any], batch_size: int
    ) -> dict[str, np.ndarray]:
        values = {}
        for key in RESIDUAL_KEYS:
            if key not in outputs:
                raise ValueError(f"missing residual output: {key}")
            value = np.asarray(outputs[key], dtype=np.float32)
            if value.shape != (batch_size,):
                raise ValueError("residual batches must be scalar per environment")
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite residual output: {key}")
            channel = key.split("/", 1)[1]
            values[channel] = value
        return values

    @staticmethod
    def _empty_outputs(batch_size: int) -> dict[str, np.ndarray]:
        outputs = {
            "detector/step": np.empty(batch_size, np.int64),
            "detector/change_probability": np.zeros(batch_size, np.float32),
            "detector/dominant_channel": np.zeros(batch_size, np.uint8),
            "detector/boundary": np.zeros(batch_size, bool),
            "detector/regime": np.empty(batch_size, np.int32),
            "detector/armed": np.zeros(batch_size, bool),
            "detector/cooldown_remaining": np.zeros(batch_size, np.float32),
        }
        for channel in CHANNELS:
            outputs[f"detector/{channel}_z"] = np.zeros(batch_size, np.float32)
            outputs[f"detector/{channel}_cusum"] = np.zeros(batch_size, np.float32)
        return outputs

    def _fill_empty_event(self, outputs: dict[str, np.ndarray], index: int) -> None:
        state = self._detectors[index].state_dict()
        outputs["detector/step"][index] = self._steps[index]
        outputs["detector/regime"][index] = self._regimes[index]
        outputs["detector/armed"][index] = bool(state["armed"])
        outputs["detector/cooldown_remaining"][index] = self._cooldown_remaining(index)

    def _fill_event(
        self,
        outputs: dict[str, np.ndarray],
        index: int,
        event: Any,
    ) -> None:
        outputs["detector/step"][index] = event.step
        outputs["detector/change_probability"][index] = event.change_probability
        outputs["detector/dominant_channel"][index] = DOMINANT_CHANNEL_CODES[
            event.dominant_channel
        ]
        outputs["detector/boundary"][index] = event.boundary
        outputs["detector/regime"][index] = self._regimes[index]
        outputs["detector/armed"][index] = bool(event.diagnostics["armed"])
        outputs["detector/cooldown_remaining"][index] = event.diagnostics[
            "cooldown_remaining"
        ]
        for channel in CHANNELS:
            outputs[f"detector/{channel}_z"][index] = event.diagnostics[
                f"{channel}/z"
            ]
            outputs[f"detector/{channel}_cusum"][index] = event.diagnostics[
                f"{channel}/cusum"
            ]

    def _cooldown_remaining(self, index: int) -> float:
        state = self._detectors[index].state_dict()
        return float(
            max(
                0,
                self.config.cooldown
                - (self._steps[index] - cast(int, state["last_boundary"])),
            )
        )

    def _write_event(
        self,
        index: int,
        values: Mapping[str, np.ndarray],
        event: Any,
    ) -> None:
        if self._event_file is None:
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            self._event_file = self.event_path.open(
                "a", encoding="utf-8", buffering=1
            )
        record = {
            "step": event.step,
            "env_index": index,
            "residuals": {
                channel: float(values[channel][index]) for channel in CHANNELS
            },
            "change_probability": float(event.change_probability),
            "dominant_channel": event.dominant_channel,
            "boundary": bool(event.boundary),
            "regime": self._regimes[index],
            "diagnostics": {
                key: float(value) for key, value in event.diagnostics.items()
            },
        }
        self._event_file.write(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        )
        if event.boundary:
            self._event_file.flush()

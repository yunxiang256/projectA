"""Host-side sequential detector facade for online DreamerV3 residuals."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np

from shift_dreamer.detector import CHANNELS, DetectorConfig, MultiChannelCUSUM
from shift_dreamer.distributional_latent import (
    DistributionalLatentRecord,
    DistributionalLatentWriter,
)
from shift_dreamer.latent_transition import (
    LatentTransitionRecord,
    LatentTransitionWriter,
)
from shift_dreamer.online_residuals import (
    DISTRIBUTIONAL_LATENT_OUTPUT_KEYS,
    DISTRIBUTIONAL_LATENT_SCALAR_OUTPUT_KEYS,
    LATENT_OUTPUT_KEYS,
    LATENT_SCALAR_OUTPUT_KEYS,
    PRIOR_RESIDUAL_KEYS,
    RESIDUAL_KEYS,
)
from shift_dreamer.router import (
    RouteDecision,
    RouterConfig,
    SparseLikelihoodRouter,
)
from shift_dreamer.shadow_reference import ShadowConfig, ShadowReference
from shift_dreamer.trainable_agent import dense_route_from_sparse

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
        router_config: RouterConfig | None = None,
        adapter_dir: Path | None = None,
        trainable_adapters: bool = False,
        shadow_config: ShadowConfig | None = None,
        latent_artifact_dir: Path | None = None,
        distributional_latent_artifact_dir: Path | None = None,
    ) -> None:
        self._agent = agent
        self.config = config
        self.event_path = Path(event_path)
        self._detectors: list[MultiChannelCUSUM] = []
        self._steps: list[int] = []
        self._regimes: list[int] = []
        self._pending_state: Mapping[str, object] | None = None
        self._event_file: Any = None
        self._router_config = router_config
        self._trainable_adapters = trainable_adapters
        if trainable_adapters and router_config is None:
            raise ValueError("trainable adapters require router configuration")
        if adapter_dir is not None and router_config is None:
            raise ValueError("adapter artifacts require router configuration")
        self.adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self._adapter_event_file: Any = None
        self._routers: list[SparseLikelihoodRouter] = []
        self._current_route: np.ndarray | None = None
        self._shadow = (
            ShadowReference(agent, shadow_config) if shadow_config is not None else None
        )
        self._shadow_probabilities: np.ndarray | None = None
        self._latent_artifact_dir = (
            Path(latent_artifact_dir) if latent_artifact_dir is not None else None
        )
        self._latent_writers: list[LatentTransitionWriter] = []
        self._distributional_latent_artifact_dir = (
            Path(distributional_latent_artifact_dir)
            if distributional_latent_artifact_dir is not None
            else None
        )
        self._distributional_latent_writers: list[
            DistributionalLatentWriter
        ] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._agent, name)

    def init_policy(self, batch_size: int) -> Any:
        carry = self._agent.init_policy(batch_size)
        self._initialize_detectors(batch_size)
        if self._latent_artifact_dir is not None:
            for writer in self._latent_writers:
                writer.close()
            self._latent_writers = [
                LatentTransitionWriter(
                    self._latent_artifact_dir / f"env000-instance{index:03d}.jsonl",
                    overwrite=True,
                )
                for index in range(batch_size)
            ]
        if self._distributional_latent_artifact_dir is not None:
            for writer in self._distributional_latent_writers:
                writer.close()
            self._distributional_latent_writers = [
                DistributionalLatentWriter(
                    self._distributional_latent_artifact_dir
                    / f"env000-instance{index:03d}.jsonl",
                    overwrite=True,
                )
                for index in range(batch_size)
            ]
        if self._shadow is not None and self._shadow.enabled:
            self._shadow.init_policy(batch_size)
            self._shadow_probabilities = np.zeros(batch_size, np.float32)
        return carry

    def policy(self, carry: Any, obs: Mapping[str, Any], mode: str = "train"):
        first = np.asarray(obs["is_first"], dtype=bool)
        batch_size = len(first)
        if len(self._detectors) != batch_size:
            raise ValueError("detector batch size does not match policy batch")
        route_used: np.ndarray | None = None
        policy_carry = carry
        if self._trainable_adapters and self._router_config is not None:
            if self._current_route is None:
                raise RuntimeError("adapter route state is not initialized")
            route_used = self._current_route.copy()
            route_used[first] = 0
            try:
                enc_carry, dyn_carry, dec_carry, prevact = carry
                policy_carry = (
                    enc_carry,
                    dict(
                        dyn_carry,
                        adapter_route=[
                            jax.device_put(route_used[index])
                            for index in range(batch_size)
                        ],
                    ),
                    dec_carry,
                    prevact,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "trainable adapter policy carry must contain RSSM route"
                ) from error
        carry, acts, upstream_outs = self._agent.policy(policy_carry, obs, mode)
        if self._shadow is not None and self._shadow.enabled:
            if self._shadow_probabilities is None:
                raise RuntimeError("shadow probabilities are not initialized")
            next_step = max(self._steps, default=-1) + 1
            self._shadow.before_policy(next_step, self._shadow_probabilities)
            shadow_outs = self._shadow.policy(obs, mode)
            values = self._shadow.contrast_batches(upstream_outs, shadow_outs)
        else:
            values = self._residual_batches(upstream_outs, batch_size)
        outputs = dict(upstream_outs)
        latent_values = (
            self._latent_batches(upstream_outs, batch_size)
            if self._latent_artifact_dir is not None
            else None
        )
        distributional_values = (
            self._distributional_latent_batches(upstream_outs, batch_size)
            if self._distributional_latent_artifact_dir is not None
            else None
        )
        detector_outputs = self._empty_outputs(batch_size)
        adapter_outputs = (
            self._empty_adapter_outputs(batch_size)
            if self._router_config is not None
            else None
        )
        events: list[Any] = []
        for index in range(batch_size):
            if first[index]:
                if self._current_route is not None:
                    self._current_route[index] = 0
                self._fill_empty_event(detector_outputs, index)
                if adapter_outputs is not None:
                    self._fill_empty_adapter(adapter_outputs, index)
                continue
            self._steps[index] += 1
            if latent_values is not None:
                self._latent_writers[index].write(
                    LatentTransitionRecord(
                        step=self._steps[index],
                        posterior=tuple(
                            float(value)
                            for value in latent_values["latent/posterior"][index]
                        ),
                        action=tuple(
                            float(value)
                            for value in latent_values["latent/action"][index]
                        ),
                        prior_next=tuple(
                            float(value)
                            for value in latent_values["latent/prior_next"][index]
                        ),
                        posterior_next=tuple(
                            float(value)
                            for value in latent_values["latent/posterior_next"][index]
                        ),
                        reward_error=float(latent_values["latent/reward_error"][index]),
                    )
                )
            if distributional_values is not None:
                self._distributional_latent_writers[index].write(
                    DistributionalLatentRecord(
                        step=self._steps[index],
                        posterior_deter=tuple(
                            float(value)
                            for value in distributional_values[
                                "latent/posterior_deter"
                            ][index]
                        ),
                        action=tuple(
                            float(value)
                            for value in distributional_values["latent/action"][index]
                        ),
                        prior_deter_next=tuple(
                            float(value)
                            for value in distributional_values[
                                "latent/prior_deter_next"
                            ][index]
                        ),
                        posterior_deter_next=tuple(
                            float(value)
                            for value in distributional_values[
                                "latent/posterior_deter_next"
                            ][index]
                        ),
                        prior_logits_next=tuple(
                            tuple(float(value) for value in row)
                            for row in distributional_values[
                                "latent/prior_logits_next"
                            ][index]
                        ),
                        posterior_logits_next=tuple(
                            tuple(float(value) for value in row)
                            for row in distributional_values[
                                "latent/posterior_logits_next"
                            ][index]
                        ),
                        physics_error=(
                            float(
                                distributional_values["latent/physics_error"][index]
                            )
                            if "latent/physics_error" in distributional_values
                            else None
                        ),
                    )
                )
            event = self._detectors[index].update(
                {channel: float(values[channel][index]) for channel in CHANNELS},
                self._steps[index],
            )
            events.append(event)
            if self._shadow_probabilities is not None:
                self._shadow_probabilities[index] = event.change_probability
            if event.boundary:
                self._regimes[index] += 1
            self._fill_event(detector_outputs, index, event)
            if adapter_outputs is not None:
                self._fill_route(adapter_outputs, index, values, self._steps[index])
            self._write_event(index, values, event)
        if self._shadow is not None and self._shadow.enabled:
            self._shadow.after_events(events)
        outputs.update(detector_outputs)
        if adapter_outputs is not None:
            if self._trainable_adapters:
                if route_used is None:
                    raise RuntimeError("adapter route output is not initialized")
                adapter_outputs["adapter/route"] = route_used
            outputs.update(adapter_outputs)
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
                "routers": (
                    [router.state_dict() for router in self._routers]
                    if self._router_config is not None
                    else None
                ),
                "current_route": (
                    self._current_route.tolist()
                    if self._current_route is not None
                    else None
                ),
            }
        payload: dict[str, object] = {
            "base_agent": self._agent.save(),
            "shift_detector": detector_state,
        }
        if self._shadow is not None:
            payload["shadow_reference"] = self._shadow.state_dict()
        return payload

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
        if self._shadow is not None:
            raw_shadow = data.get("shadow_reference")
            if regex is None and isinstance(raw_shadow, Mapping):
                self._shadow.load_state_dict(raw_shadow)
            elif regex is None:
                self._shadow.reset()
        if regex is None:
            state = data["shift_detector"]
            if not isinstance(state, Mapping):
                raise ValueError("shift_detector checkpoint is invalid")
            self._pending_state = state

    def close(self) -> None:
        if self._event_file is not None:
            self._event_file.close()
            self._event_file = None
        if self._adapter_event_file is not None:
            self._adapter_event_file.close()
            self._adapter_event_file = None
        for writer in self._latent_writers:
            writer.close()
        self._latent_writers = []
        for writer in self._distributional_latent_writers:
            writer.close()
        self._distributional_latent_writers = []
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
            self._routers = (
                [SparseLikelihoodRouter(self._router_config) for _ in range(batch_size)]
                if self._router_config is not None
                else []
            )
            self._current_route = (
                np.zeros((batch_size, self._router_config.capacity), np.float32)
                if self._trainable_adapters and self._router_config is not None
                else None
            )
            return
        state = self._pending_state
        if (
            state.get("steps") == []
            and state.get("regimes") == []
            and state.get("detectors") == []
        ):
            self._pending_state = None
            return self._initialize_detectors(batch_size)
        version = state.get("version")
        if version != STATE_VERSION:
            raise ValueError("shift_detector checkpoint version")
        raw_steps = state.get("steps")
        raw_regimes = state.get("regimes")
        raw_detectors = state.get("detectors")
        raw_routers = state.get("routers")
        raw_current_route = state.get("current_route")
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
            isinstance(value, bool) or not isinstance(value, int) for value in raw_steps
        ):
            raise ValueError("shift_detector checkpoint counters")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in raw_regimes
        ):
            raise ValueError("shift_detector checkpoint counters")
        routers: list[SparseLikelihoodRouter] = []
        if self._router_config is None:
            if raw_routers is not None:
                raise ValueError("shift_detector checkpoint router configuration")
        else:
            if not isinstance(raw_routers, list) or len(raw_routers) != batch_size:
                raise ValueError("shift_detector checkpoint router batch size")
            routers = [
                SparseLikelihoodRouter(self._router_config) for _ in range(batch_size)
            ]
            for router, raw_router in zip(routers, raw_routers, strict=True):
                if not isinstance(raw_router, Mapping):
                    raise ValueError("shift_detector checkpoint router")
                router.load_state_dict(raw_router)
        current_route: np.ndarray | None = None
        if self._trainable_adapters and self._router_config is not None:
            if raw_current_route is None:
                current_route = np.zeros(
                    (batch_size, self._router_config.capacity), np.float32
                )
            else:
                current_route = np.asarray(raw_current_route, np.float32)
                expected = (batch_size, self._router_config.capacity)
                if (
                    current_route.shape != expected
                    or not np.isfinite(current_route).all()
                ):
                    raise ValueError("shift_detector checkpoint current route")
        elif raw_current_route is not None:
            raise ValueError("shift_detector checkpoint route configuration")
        self._detectors = detectors
        self._steps = list(raw_steps)
        self._regimes = list(raw_regimes)
        self._routers = routers
        self._current_route = current_route
        self._pending_state = None

    def _clear_detectors(self) -> None:
        self._detectors = []
        self._steps = []
        self._regimes = []
        self._routers = []
        self._current_route = None
        self._pending_state = None
        self._shadow_probabilities = None

    @staticmethod
    def _residual_batches(
        outputs: Mapping[str, Any], batch_size: int
    ) -> dict[str, np.ndarray]:
        keys = (
            PRIOR_RESIDUAL_KEYS
            if all(key in outputs for key in PRIOR_RESIDUAL_KEYS)
            else RESIDUAL_KEYS
        )
        values = {}
        for key in keys:
            if key not in outputs:
                raise ValueError(f"missing residual output: {key}")
            value = np.asarray(outputs[key], dtype=np.float32)
            if value.shape != (batch_size,):
                raise ValueError("residual batches must be scalar per environment")
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite residual output: {key}")
            channel = key.split("/", 1)[1].removeprefix("prior_")
            values[channel] = value
        return values

    @staticmethod
    def _latent_batches(
        outputs: Mapping[str, Any], batch_size: int
    ) -> dict[str, np.ndarray]:
        values: dict[str, np.ndarray] = {}
        for key in LATENT_OUTPUT_KEYS:
            if key not in outputs:
                raise ValueError(f"missing latent output: {key}")
            value = np.asarray(outputs[key], dtype=np.float32)
            if value.ndim != 2 or value.shape[0] != batch_size:
                raise ValueError("latent outputs must be batch-by-vector arrays")
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite latent output: {key}")
            values[key] = value
        for key in LATENT_SCALAR_OUTPUT_KEYS:
            if key not in outputs:
                raise ValueError(f"missing latent output: {key}")
            value = np.asarray(outputs[key], dtype=np.float32)
            if value.shape != (batch_size,):
                raise ValueError("latent scalar outputs must be batch scalars")
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite latent output: {key}")
            values[key] = value
        expected = {
            len(values["latent/posterior"][0]),
            len(values["latent/prior_next"][0]),
            len(values["latent/posterior_next"][0]),
        }
        if len(expected) != 1:
            raise ValueError("latent feature dimensions must match")
        return values

    @staticmethod
    def _distributional_latent_batches(
        outputs: Mapping[str, Any], batch_size: int
    ) -> dict[str, np.ndarray]:
        values: dict[str, np.ndarray] = {}
        for key in DISTRIBUTIONAL_LATENT_OUTPUT_KEYS:
            if key not in outputs:
                raise ValueError(f"missing distributional latent output: {key}")
            value = np.asarray(outputs[key], dtype=np.float32)
            if key.endswith("logits_next"):
                valid_shape = value.ndim == 3 and value.shape[0] == batch_size
            else:
                valid_shape = value.ndim == 2 and value.shape[0] == batch_size
            if not valid_shape:
                raise ValueError(
                    "distributional latent outputs have invalid batch shape"
                )
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite distributional latent output: {key}")
            values[key] = value
        for key in DISTRIBUTIONAL_LATENT_SCALAR_OUTPUT_KEYS:
            if key in outputs:
                value = np.asarray(outputs[key], dtype=np.float32)
                if value.shape != (batch_size,):
                    raise ValueError(
                        "distributional latent scalar outputs must be batch scalars"
                    )
                if not np.isfinite(value).all():
                    raise ValueError(
                        f"non-finite distributional latent output: {key}"
                    )
                values[key] = value
        deter_dims = {
            len(values["latent/posterior_deter"][0]),
            len(values["latent/prior_deter_next"][0]),
            len(values["latent/posterior_deter_next"][0]),
        }
        if len(deter_dims) != 1:
            raise ValueError("distributional deter dimensions must match")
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

    @staticmethod
    def _empty_adapter_outputs(batch_size: int) -> dict[str, np.ndarray]:
        return {
            "adapter/id_0": np.full(batch_size, -1, np.int32),
            "adapter/id_1": np.full(batch_size, -1, np.int32),
            "adapter/weight_0": np.zeros(batch_size, np.float32),
            "adapter/weight_1": np.zeros(batch_size, np.float32),
            "adapter/event": np.zeros(batch_size, np.uint8),
        }

    @staticmethod
    def _fill_empty_adapter(outputs: dict[str, np.ndarray], index: int) -> None:
        outputs["adapter/id_0"][index] = -1
        outputs["adapter/id_1"][index] = -1
        outputs["adapter/event"][index] = 0
        if "adapter/route" in outputs:
            outputs["adapter/route"][index] = 0

    def _fill_route(
        self,
        outputs: dict[str, np.ndarray],
        index: int,
        values: Mapping[str, np.ndarray],
        step: int,
    ) -> None:
        if not self._routers:
            return
        context = np.asarray(
            [values[channel][index] for channel in CHANNELS], np.float32
        )
        decision = self._routers[index].route(context, None, step)
        for slot, adapter_id in enumerate(decision.adapter_ids):
            outputs[f"adapter/id_{slot}"][index] = adapter_id
            outputs[f"adapter/weight_{slot}"][index] = decision.weights[slot]
        if self._current_route is not None and self._router_config is not None:
            self._current_route[index] = dense_route_from_sparse(
                decision.adapter_ids, decision.weights, self._router_config.capacity
            )
        raw_event = decision.event.get("event")
        event = raw_event if isinstance(raw_event, str) else ""
        outputs["adapter/event"][index] = {"allocate": 1, "reuse": 2, "merge": 3}.get(
            event, 0
        )
        self._write_route(index, step, decision)
        self._write_adapter_state()

    def _write_route(self, index: int, step: int, decision: RouteDecision) -> None:
        if self.adapter_dir is None:
            return
        if self._adapter_event_file is None:
            self.adapter_dir.mkdir(parents=True, exist_ok=True)
            self._adapter_event_file = (self.adapter_dir / "events.jsonl").open(
                "a", encoding="utf-8", buffering=1
            )
        record = {
            "step": step,
            "env_index": index,
            "adapter_ids": list(decision.adapter_ids),
            "weights": list(decision.weights),
            "event": decision.event,
            "confidence": decision.confidence,
        }
        self._adapter_event_file.write(
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )

    def _write_adapter_state(self) -> None:
        if self.adapter_dir is None or self._router_config is None:
            return
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "version": STATE_VERSION,
            "config": asdict(self._router_config),
            "routers": [router.state_dict() for router in self._routers],
        }
        path = self.adapter_dir / "state.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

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
            outputs[f"detector/{channel}_z"][index] = event.diagnostics[f"{channel}/z"]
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
            self._event_file = self.event_path.open("a", encoding="utf-8", buffering=1)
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

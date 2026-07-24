"""Checkpointed shadow policy reference for oracle-free shift detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

import jax
import numpy as np

from shift_dreamer.online_residuals import PRIOR_RESIDUAL_KEYS

CHANNELS = ("dynamics", "observation", "reward")
FORBIDDEN_TERMS = ("oracle", "factor", "scale", "schedule")
STATE_VERSION = 1


@dataclass(frozen=True)
class ShadowConfig:
    enabled: bool = True
    sync_interval: int = 1000
    freeze_probability: float = 0.25
    rebaseline_dwell: int = 1000
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if self.sync_interval <= 0:
            raise ValueError("sync_interval must be positive")
        if not 0.0 <= self.freeze_probability <= 1.0:
            raise ValueError("freeze_probability must be between zero and one")
        if self.rebaseline_dwell <= 0:
            raise ValueError("rebaseline_dwell must be positive")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")


class ShadowReference:
    """Run a stale policy copy and form signed shadow/control contrasts."""

    def __init__(self, agent: Any, config: ShadowConfig | None = None) -> None:
        self.agent = agent
        self.config = config or ShadowConfig()
        self._params: Any = None
        self._carry: Any = None
        self._pending_state: Mapping[str, object] | None = None
        self._batch_size: int | None = None
        self._sync_step = -1
        self._shadow_counter = 0
        self._frozen = False
        self._stable_steps = 0

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def frozen(self) -> bool:
        return self._frozen

    def init_policy(self, batch_size: int) -> None:
        if not self.enabled:
            return
        self._batch_size = batch_size
        if self._pending_state is not None:
            state = self._pending_state
            self._params = state.get("shadow_params")
            self._carry = state.get("carry")
            self._sync_step = cast(int, state["sync_step"])
            self._shadow_counter = cast(int, state["shadow_counter"])
            self._frozen = bool(state["frozen"])
            self._stable_steps = cast(int, state["stable_steps"])
            self._pending_state = None
        if self._params is None:
            params = getattr(self.agent, "policy_params", None)
            if params is None:
                raise ValueError("shadow policy contract requires policy_params")
            self._params = self._clone_tree(params)
        if self._carry is None:
            init = getattr(self.agent, "init_policy", None)
            if init is None:
                raise ValueError("shadow policy contract requires init_policy")
            self._carry = init(batch_size)
        if self._sync_step < 0:
            self._sync(0)

    def before_policy(self, step: int, probabilities: np.ndarray) -> None:
        if not self.enabled:
            return
        if self._params is None or self._carry is None:
            raise RuntimeError("shadow reference is not initialized")
        probabilities = np.asarray(probabilities, np.float32)
        if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
            raise ValueError("shadow probabilities must be finite vector")
        if (probabilities >= self.config.freeze_probability).any():
            self._frozen = True
            self._stable_steps = 0
        if not self._frozen and step - self._sync_step >= self.config.sync_interval:
            self._sync(step)

    def policy(
        self, obs: Mapping[str, Any], mode: str = "train"
    ) -> Mapping[str, Any]:
        if not self.enabled:
            return {}
        if self._params is None or self._carry is None:
            raise RuntimeError("shadow reference is not initialized")
        if hasattr(self.agent, "shadow_policy"):
            result = self.agent.shadow_policy(self._params, self._carry, obs, mode)
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("shadow policy contract result")
            self._carry, outputs = result
        else:
            self._carry, outputs = self._private_policy(obs, mode)
        if not isinstance(outputs, Mapping):
            raise ValueError("shadow policy outputs must be a mapping")
        if any(term in key.lower() for key in outputs for term in FORBIDDEN_TERMS):
            raise ValueError("shadow outputs contain forbidden metadata")
        return outputs

    def after_events(self, events: Sequence[Any]) -> None:
        if not self.enabled or not self._frozen:
            return
        if any(event.boundary for event in events):
            self._stable_steps = 0
            return
        stable = events and all(
            float(event.diagnostics.get("armed", 0.0)) >= 1.0
            for event in events
        )
        if stable:
            self._stable_steps += len(events)
            if self._stable_steps >= self.config.rebaseline_dwell:
                self._frozen = False
                self._stable_steps = 0
                self._sync_step = -1

    def contrast_batches(
        self,
        control_outputs: Mapping[str, Any],
        shadow_outputs: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        values: dict[str, np.ndarray] = {}
        for key in PRIOR_RESIDUAL_KEYS:
            if key not in control_outputs or key not in shadow_outputs:
                raise ValueError(f"missing shadow residual output: {key}")
            control = np.asarray(control_outputs[key], np.float32)
            shadow = np.asarray(shadow_outputs[key], np.float32)
            if control.shape != shadow.shape or control.ndim != 1:
                raise ValueError("shadow residual batches must be scalar vectors")
            if not np.isfinite(control).all() or not np.isfinite(shadow).all():
                raise ValueError("shadow residuals must be finite")
            channel = key.rsplit("/", 1)[1].removeprefix("prior_")
            values[channel] = (
                np.log1p(np.maximum(shadow, 0.0) / self.config.epsilon)
                - np.log1p(np.maximum(control, 0.0) / self.config.epsilon)
            ).astype(np.float32)
        if set(values) != set(CHANNELS):
            raise ValueError("shadow residual channels")
        return values

    def reset(self) -> None:
        self._params = None
        self._carry = None
        self._pending_state = None
        self._batch_size = None
        self._sync_step = -1
        self._shadow_counter = 0
        self._frozen = False
        self._stable_steps = 0

    def state_dict(self) -> dict[str, object]:
        return {
            "version": STATE_VERSION,
            "config": asdict(self.config),
            "sync_step": self._sync_step,
            "shadow_counter": self._shadow_counter,
            "frozen": self._frozen,
            "stable_steps": self._stable_steps,
            "shadow_params": self._host_tree(self._params),
            "carry": self._host_tree(self._carry),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {
            "version", "config", "sync_step", "shadow_counter", "frozen",
            "stable_steps", "shadow_params", "carry",
        }
        if set(state) != expected or state.get("version") != STATE_VERSION:
            raise ValueError("shadow reference state")
        raw_config = state.get("config")
        if raw_config != asdict(self.config):
            raise ValueError("shadow reference config")
        for key in ("sync_step", "shadow_counter", "stable_steps"):
            value = state[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < -1:
                raise ValueError("shadow reference counters")
        if not isinstance(state["frozen"], bool):
            raise ValueError("shadow reference frozen")
        if self._batch_size is None:
            self._pending_state = state
        else:
            self._params = state["shadow_params"]
            self._carry = state["carry"]
            self._sync_step = cast(int, state["sync_step"])
            self._shadow_counter = cast(int, state["shadow_counter"])
            self._frozen = bool(state["frozen"])
            self._stable_steps = cast(int, state["stable_steps"])

    @staticmethod
    def _clone_tree(value: Any) -> Any:
        return jax.tree.map(
            lambda item: item.copy() if hasattr(item, "copy") else item, value
        )

    @staticmethod
    def _host_tree(value: Any) -> Any:
        if value is None:
            return None
        return jax.device_get(value)

    def _sync(self, step: int) -> None:
        params = getattr(self.agent, "policy_params", None)
        if params is None:
            raise ValueError("shadow policy contract requires policy_params")
        self._params = self._clone_tree(params)
        self._sync_step = step

    def _private_policy(
        self, obs: Mapping[str, Any], mode: str
    ) -> tuple[Any, Mapping[str, Any]]:
        required = (
            "policy_lock", "policy_sharded", "policy_mirrored", "_stack",
            "_split", "_seeds", "_policy", "_take_outs",
        )
        if any(not hasattr(self.agent, name) for name in required):
            raise ValueError("shadow policy contract is incomplete")
        from embodied.jax import internal  # pyright: ignore[reportMissingImports]

        with self.agent.policy_lock:
            obs_device = internal.device_put(obs, self.agent.policy_sharded)
            seed = self.agent._seeds(
                self._shadow_counter, self.agent.policy_mirrored
            )
            self._shadow_counter += 1
            carry = internal.to_global(
                self.agent._stack(self._carry), self.agent.policy_sharded
            )
            carry, acts, outputs = self.agent._policy(
                self._params, seed, carry, obs_device, mode
            )
        del acts
        outputs = self.agent._take_outs(
            internal.fetch_async(({}, outputs))
        )[1]
        self._carry = self.agent._split(internal.to_local(carry))
        return self._carry, outputs

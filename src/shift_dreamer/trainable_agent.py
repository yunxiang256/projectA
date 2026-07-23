"""SHIFT-side DreamerV3 Agent wiring for trainable RSSM adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from shift_dreamer.trainable_adapter import TrainableAdapterConfig
from shift_dreamer.trainable_rssm import make_trainable_rssm_class


def dense_route_from_sparse(
    adapter_ids: Any, weights: Any, capacity: int
) -> np.ndarray:
    """Scatter a sparse top-k route into a fixed-width normalized vector."""
    ids = np.asarray(adapter_ids)
    values = np.asarray(weights, np.float32)
    if ids.ndim != 1 or values.shape != ids.shape:
        raise ValueError("sparse route shapes must match")
    if ids.size == 0:
        return np.zeros(capacity, np.float32)
    if (
        np.issubdtype(ids.dtype, np.floating)
        and not np.equal(ids, ids.astype(np.int64)).all()
    ):
        raise ValueError("adapter ids must be integers")
    ids = ids.astype(np.int64, copy=False)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("route weights must be finite and non-negative")
    missing = ids == -1
    if np.any(missing & (values != 0)):
        raise ValueError("missing adapter ids require zero weights")
    active = ~missing
    if np.any((ids[active] < 0) | (ids[active] >= capacity)):
        raise ValueError("adapter id is outside capacity")
    route = np.zeros(capacity, np.float32)
    np.add.at(route, ids[active], values[active])
    total = float(route.sum())
    if total and not np.isclose(total, 1.0, atol=1e-5):
        raise ValueError("route weights must be normalized")
    return route


def make_trainable_agent_class(
    base_agent: type[Any],
    upstream_rssm: Any,
    adapter_config: TrainableAdapterConfig,
) -> type[Any]:
    """Replace only the upstream RSSM with the SHIFT trainable subclass."""
    rssm_base = getattr(upstream_rssm, "RSSM", upstream_rssm)
    trainable_rssm = make_trainable_rssm_class(rssm_base, adapter_config)

    class TrainableAgent(base_agent):
        def __init__(self, obs_space: Any, act_space: Any, config: Any):
            super().__init__(obs_space, act_space, config)
            dyn_kwargs = config.dyn[config.dyn.typ]
            self.dyn = trainable_rssm(
                self.act_space, **dyn_kwargs, name="dyn"
            )
            self.modules = [self.dyn, *self.modules[1:]]
            self.opt.modules = self.modules

        def _with_route(self, carry: Any, route: Any) -> Any:
            enc_carry, dyn_carry, dec_carry = carry
            dyn_carry = dict(dyn_carry, adapter_route=route)
            return enc_carry, dyn_carry, dec_carry

        def _apply_replay_context(self, carry: Any, data: Mapping[str, Any]):
            if "adapter/route" not in data:
                raise ValueError("adapter-enabled replay is missing adapter/route")
            carry, obs, prevact, stepid = super()._apply_replay_context(
                carry, data
            )
            route = data["adapter/route"]
            if self.config.replay_context:
                route = route[:, self.config.replay_context:]
            expected = (*obs["is_first"].shape, adapter_config.capacity)
            if route.shape != expected:
                raise ValueError("adapter replay route shape")
            obs = dict(obs, **{"adapter/route": route})
            static_route = route[:, -1]
            return self._with_route(carry, static_route), obs, prevact, stepid

        def loss(self, carry: Any, obs: Mapping[str, Any], prevact: Any, training: Any):
            route = obs.get("adapter/route")
            if route is not None:
                carry = self._with_route(carry, route)
            return super().loss(carry, obs, prevact, training)

    TrainableAgent.__name__ = f"Trainable{base_agent.__name__}"
    return TrainableAgent

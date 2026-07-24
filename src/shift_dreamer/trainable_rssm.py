"""SHIFT-side RSSM transition adapter without modifying upstream code."""

from __future__ import annotations

import sys
from typing import Any

import jax.numpy as jnp
import numpy as np

from shift_dreamer.trainable_adapter import (
    TrainableAdapterConfig,
    TrainableLowRankBank,
)


def validate_dense_route(route: Any, capacity: int) -> np.ndarray:
    """Validate host-side route values before entering a JAX transform."""
    value = np.asarray(route, np.float32)
    if value.ndim < 1 or value.shape[-1] != capacity:
        raise ValueError("route shape must end in adapter capacity")
    if not np.isfinite(value).all():
        raise ValueError("route values must be finite")
    if (value < 0).any():
        raise ValueError("route values must be non-negative")
    sums = value.sum(-1)
    nonzero = np.abs(sums) > 1e-6
    if np.any(nonzero & ~np.isclose(sums, 1.0, atol=1e-5)):
        raise ValueError("route rows must be normalized or all zero")
    return value

def make_trainable_rssm_class(
    base_rssm: type[Any],
    adapter_config: TrainableAdapterConfig,
) -> type[Any]:
    """Create an RSSM subclass with a static low-rank transition residual."""

    upstream = sys.modules[base_rssm.__module__]
    nn = upstream.nn
    nj = upstream.nj
    sg = upstream.sg
    jax = upstream.jax
    elements = upstream.elements

    class TrainableAdapterRSSM(base_rssm):
        __annotations__ = dict(base_rssm.__annotations__)
        for _field, _default in base_rssm._defaults.items():
            locals()[_field] = _default

        @property
        def entry_space(self) -> dict[str, Any]:
            spaces = dict(super().entry_space)
            spaces["adapter_route"] = elements.Space(
                np.float32, (adapter_config.capacity,)
            )
            return spaces

        def initial(self, bsize: int) -> dict[str, Any]:
            carry = dict(super().initial(bsize))
            carry["adapter_route"] = jnp.zeros(
                (bsize, adapter_config.capacity),
                dtype=carry["deter"].dtype,
            )
            return carry

        def truncate(self, entries: Any, carry: Any = None) -> Any:
            base_entries = {
                key: entries[key] for key in ("deter", "stoch")
            }
            result = dict(super().truncate(base_entries, carry))
            if "adapter_route" not in entries:
                raise ValueError("adapter replay entry missing adapter_route")
            result["adapter_route"] = entries["adapter_route"][:, -1]
            return result

        def _validate_route(self, route: Any) -> None:
            if isinstance(route, jax.core.Tracer):
                return
            validate_dense_route(route, adapter_config.capacity)

        def _route(self, carry: Any, route: Any | None) -> Any:
            if route is None:
                route = carry["adapter_route"]
            route = jnp.asarray(route, dtype=carry["deter"].dtype)
            self._validate_route(route)
            expected = (*carry["deter"].shape[:-1], adapter_config.capacity)
            if route.shape != expected:
                raise ValueError("route shape must match RSSM carry")
            return route

        def _observe(
            self, carry: Any, tokens: Any, action: Any, reset: Any,
            training: Any, route: Any | None = None,
        ) -> Any:
            route = self._route(carry, route)
            carry, tokens, action = nn.cast((carry, tokens, action))
            route = nn.cast(route)
            deter, stoch, action = nn.mask(
                (carry["deter"], carry["stoch"], action), ~reset
            )
            route = nn.mask(route, ~reset)
            action = nn.DictConcat(self.act_space, 1)(action)
            action = nn.mask(action, ~reset)
            deter = self._core(deter, stoch, action, route, True)
            tokens = tokens.reshape((*deter.shape[:-1], -1))
            x = tokens if self.absolute else jnp.concatenate([deter, tokens], -1)
            for i in range(self.obslayers):
                x = self.sub(f"obs{i}", nn.Linear, self.hidden, **self.kw)(x)
                x = nn.act(self.act)(
                    self.sub(f"obs{i}norm", nn.Norm, self.norm)(x)
                )
            logit = self._logit("obslogit", x)
            stoch = nn.cast(self._dist(logit).sample(seed=nj.seed()))
            carry = dict(deter=deter, stoch=stoch, adapter_route=route)
            feat = dict(
                deter=deter, stoch=stoch, logit=logit, adapter_route=route
            )
            entry = dict(deter=deter, stoch=stoch, adapter_route=route)
            return carry, (entry, feat)

        def observe(
            self, carry: Any, tokens: Any, action: Any, reset: Any,
            training: Any, single: bool = False, route: Any | None = None,
        ) -> Any:
            if route is not None:
                self._validate_route(route)
            carry, tokens, action = nn.cast((carry, tokens, action))
            if single:
                carry, (entry, feat) = self._observe(
                    carry, tokens, action, reset, training, route
                )
                return carry, entry, feat
            unroll = (
                jax.tree.leaves(tokens)[0].shape[1]
                if self.unroll else 1
            )
            dense_route: Any = (
                route if route is not None else carry["adapter_route"]
            )
            if route is None and dense_route.ndim == 3:
                carry = dict(carry, adapter_route=dense_route[:, 0])
            if dense_route.ndim == 2:
                dense_route = jnp.broadcast_to(
                    dense_route[:, None, :],
                    (*tokens.shape[:2], adapter_config.capacity),
                )
            carry, (entries, feat) = nj.scan(
                lambda c, inputs: self._observe(
                    c, inputs[0], inputs[1], inputs[2], training, inputs[3]
                ),
                carry, (tokens, action, reset, dense_route),
                unroll=unroll, axis=1,
            )
            return carry, entries, feat

        def imagine(
            self, carry: Any, policy: Any, length: int, training: Any,
            single: bool = False,
        ) -> Any:
            route = carry["adapter_route"]
            if single:
                action = policy(sg(carry)) if callable(policy) else policy
                actemb = nn.DictConcat(self.act_space, 1)(action)
                deter = self._core(
                    carry["deter"], carry["stoch"], actemb, route, True
                )
                logit = self._prior(deter)
                stoch = nn.cast(self._dist(logit).sample(seed=nj.seed()))
                carry = dict(
                    deter=deter, stoch=stoch, adapter_route=route
                )
                feat = dict(
                    deter=deter, stoch=stoch, logit=logit,
                    adapter_route=route,
                )
                return carry, (feat, action)
            unroll = length if self.unroll else 1
            if callable(policy):
                carry, (feat, action) = nj.scan(
                    lambda c, _: self.imagine(
                        c, policy, 1, training, single=True
                    ),
                    nn.cast(carry), (), length, unroll=unroll, axis=1
                )
            else:
                carry, (feat, action) = nj.scan(
                    lambda c, a: self.imagine(
                        c, a, 1, training, single=True
                    ),
                    nn.cast(carry), nn.cast(policy), length,
                    unroll=unroll, axis=1
                )
            if feat["adapter_route"].ndim == 2:
                feat = dict(
                    feat,
                    adapter_route=jnp.broadcast_to(
                        route[:, None, :],
                        (carry["deter"].shape[0], length, adapter_config.capacity),
                    ),
                )
            return carry, feat, action

        def loss(
            self, carry: Any, tokens: Any, acts: Any, reset: Any,
            training: Any, route: Any | None = None,
        ) -> Any:
            if route is not None:
                self._validate_route(route)
                carry = dict(carry, adapter_route=route)
            return super().loss(carry, tokens, acts, reset, training)

        def _core(
            self,
            deter: Any,
            stoch: Any,
            action: Any,
            route: Any | None = None,
            enabled: Any = False,
        ) -> Any:
            deter = super()._core(deter, stoch, action)
            if route is None:
                route = jnp.zeros(
                    (*deter.shape[:-1], adapter_config.capacity),
                    dtype=deter.dtype,
                )
            adapter = self.sub(
                "adapter", TrainableLowRankBank, adapter_config
            )
            return adapter(deter, route, enabled)

    TrainableAdapterRSSM.__name__ = f"Trainable{base_rssm.__name__}"
    return TrainableAdapterRSSM

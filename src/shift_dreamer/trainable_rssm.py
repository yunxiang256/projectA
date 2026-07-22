"""SHIFT-side RSSM transition adapter without modifying upstream code."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from shift_dreamer.trainable_adapter import (
    TrainableAdapterConfig,
    TrainableLowRankBank,
)


def make_trainable_rssm_class(
    base_rssm: type[Any],
    adapter_config: TrainableAdapterConfig,
) -> type[Any]:
    """Create an RSSM subclass with a static low-rank transition residual."""

    class TrainableAdapterRSSM(base_rssm):
        __annotations__ = dict(base_rssm.__annotations__)
        for _field, _default in base_rssm._defaults.items():
            locals()[_field] = _default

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

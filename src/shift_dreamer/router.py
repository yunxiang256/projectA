"""Sparse likelihood router for fixed-capacity adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from shift_dreamer.adapter_bank import AdapterBank, AdapterBankConfig

STATE_VERSION = 1


@dataclass(frozen=True)
class RouterConfig:
    capacity: int = 8
    top_k: int = 2
    context_dim: int = 8
    rank: int = 8
    novelty_threshold: float = 0.2
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.capacity < 2:
            raise ValueError("capacity must be at least two")
        if not 1 <= self.top_k <= self.capacity:
            raise ValueError("top_k must be between one and capacity")
        if self.context_dim <= 0:
            raise ValueError("context_dim must be positive")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if not np.isfinite(self.novelty_threshold):
            raise ValueError("novelty_threshold must be finite")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")


@dataclass(frozen=True)
class RouteDecision:
    adapter_ids: tuple[int, ...]
    weights: tuple[float, ...]
    event: dict[str, object]
    confidence: float


class SparseLikelihoodRouter:
    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()
        self.bank = AdapterBank(
            AdapterBankConfig(
                capacity=self.config.capacity,
                feature_dim=self.config.context_dim,
                rank=self.config.rank,
                top_k=self.config.top_k,
            )
        )
        self.prototypes = np.zeros(
            (self.config.capacity, self.config.context_dim), np.float32
        )

    def route(
        self,
        context: Any,
        predictive_scores: Any | None,
        step: int,
    ) -> RouteDecision:
        context = np.asarray(context, np.float32)
        scores = self._scores(context, predictive_scores)
        active = np.flatnonzero(self.bank.active)
        best = float(np.max(scores[active])) if len(active) else -np.inf
        if not len(active) or best < self.config.novelty_threshold:
            event = self.bank.acquire(step)
            raw_adapter_id = event.get("adapter_id", event.get("target"))
            if not isinstance(raw_adapter_id, int):
                raise RuntimeError("adapter bank event has no adapter id")
            adapter_id = raw_adapter_id
            self.prototypes[adapter_id] = context
            if event["event"] == "merge":
                raw_source = event.get("source")
                if not isinstance(raw_source, int):
                    raise RuntimeError("adapter merge event has no source")
                self.prototypes[raw_source] = 0
            return self._single(adapter_id, event, best)

        selected = sorted(
            (int(adapter_id) for adapter_id in active),
            key=lambda adapter_id: (-float(scores[adapter_id]), adapter_id),
        )[: self.config.top_k]
        selected_scores = np.asarray(
            [scores[adapter_id] for adapter_id in selected], np.float64
        )
        logits = selected_scores / self.config.temperature
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= weights.sum()
        event = self.bank.reuse(selected[0], step)
        adapter_ids = tuple(selected) + (-1,) * (self.config.top_k - len(selected))
        padded_weights = tuple(float(value) for value in weights) + (0.0,) * (
            self.config.top_k - len(selected)
        )
        return RouteDecision(
            adapter_ids=adapter_ids,
            weights=padded_weights,
            event=event,
            confidence=float(scores[selected[0]]),
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "version": STATE_VERSION,
            "config": asdict(self.config),
            "bank": self.bank.state_dict(),
            "prototypes": self.prototypes.tolist(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {"version", "config", "bank", "prototypes"}
        if set(state) != expected:
            raise ValueError("router state schema")
        if state["version"] != STATE_VERSION:
            raise ValueError("router state version")
        raw_config = state["config"]
        if not isinstance(raw_config, Mapping):
            raise ValueError("router state config")
        config = RouterConfig(**dict(raw_config))
        if config != self.config:
            raise ValueError("router state config")
        prototypes = np.asarray(state["prototypes"], np.float32)
        if (
            prototypes.shape != self.prototypes.shape
            or not np.isfinite(prototypes).all()
        ):
            raise ValueError("router state prototypes")
        raw_bank = state["bank"]
        if not isinstance(raw_bank, Mapping):
            raise ValueError("router state bank")
        bank = AdapterBank(self.bank.config)
        bank.load_state_dict(raw_bank)
        self.prototypes = prototypes
        self.bank = bank

    def _scores(
        self, context: np.ndarray, predictive_scores: Any | None
    ) -> np.ndarray:
        if (
            context.shape != (self.config.context_dim,)
            or not np.isfinite(context).all()
        ):
            raise ValueError("router context shape or values")
        if predictive_scores is not None:
            scores = np.asarray(predictive_scores, np.float32)
            if scores.shape != (self.config.capacity,) or not np.isfinite(scores).all():
                raise ValueError("router predictive score shape or values")
            return scores
        scores = np.full(self.config.capacity, -np.inf, np.float32)
        norm = np.linalg.norm(context)
        if norm == 0:
            return scores
        for adapter_id in np.flatnonzero(self.bank.active):
            prototype = self.prototypes[adapter_id]
            prototype_norm = np.linalg.norm(prototype)
            if prototype_norm:
                scores[adapter_id] = float(
                    np.dot(context, prototype) / (norm * prototype_norm)
                )
        return scores

    def _single(
        self, adapter_id: int, event: dict[str, object], confidence: float
    ) -> RouteDecision:
        ids = (adapter_id,) + (-1,) * (self.config.top_k - 1)
        weights = (1.0,) + (0.0,) * (self.config.top_k - 1)
        finite_confidence = confidence if np.isfinite(confidence) else 0.0
        return RouteDecision(ids, weights, event, float(finite_confidence))

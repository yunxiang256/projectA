"""Oracle-free online conformal CUSUM over transition-probe scores."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from shift_dreamer.transition_probe import (
    KNNTransitionProbe,
    TransitionRecord,
)


@dataclass(frozen=True)
class OnlineConformalCUSUMConfig:
    """Controls evidence accumulation and bounded reference updates."""

    drift: float = 1.0
    threshold: float = 10.0
    persistence: int = 1
    cooldown: int = 0
    pvalue_floor: float = 1e-6
    reference_update_pvalue: float = 0.2
    reference_capacity: int = 4096

    def __post_init__(self) -> None:
        if not math.isfinite(self.drift) or self.drift < 0:
            raise ValueError("drift must be finite and non-negative")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if self.persistence <= 0:
            raise ValueError("persistence must be positive")
        if self.cooldown < 0:
            raise ValueError("cooldown must be non-negative")
        if not 0 < self.pvalue_floor < 1:
            raise ValueError("pvalue_floor must be between zero and one")
        if not 0 < self.reference_update_pvalue <= 1:
            raise ValueError(
                "reference_update_pvalue must be in (0, 1]"
            )
        if self.reference_capacity <= 0:
            raise ValueError("reference_capacity must be positive")


@dataclass(frozen=True)
class ConformalCUSUMEvent:
    step: int
    score: float
    pvalue: float
    cusum: float
    boundary: bool
    reference_updated: bool


class OnlineConformalCUSUM:
    """Stream transition scores without consuming oracle metadata."""

    def __init__(
        self,
        probe: KNNTransitionProbe,
        calibration_records: (
            tuple[TransitionRecord, ...]
            | list[TransitionRecord]
            | tuple[dict[str, Any], ...]
            | list[dict[str, Any]]
        ),
        config: OnlineConformalCUSUMConfig | None = None,
    ) -> None:
        if not calibration_records:
            raise ValueError("calibration records must not be empty")
        self.probe = probe
        self.config = config or OnlineConformalCUSUMConfig()
        self._calibration_scores = tuple(
            sorted(probe.score(record) for record in calibration_records)
        )
        self._cusum = 0.0
        self._streak = 0
        self._cooldown_remaining = 0

    @property
    def reference_size(self) -> int:
        return self.probe.reference_size

    @property
    def cusum(self) -> float:
        return self._cusum

    def conformal_pvalue(self, score: float) -> float:
        if not math.isfinite(score):
            if score == math.inf:
                return 1.0 / (len(self._calibration_scores) + 1)
            raise ValueError("score must be finite")
        count = sum(
            calibration_score >= score
            for calibration_score in self._calibration_scores
        )
        return (count + 1.0) / (len(self._calibration_scores) + 1.0)

    def reset(self) -> None:
        self._cusum = 0.0
        self._streak = 0
        self._cooldown_remaining = 0

    def update(self, record: TransitionRecord | dict[str, Any]) -> ConformalCUSUMEvent:
        score = self.probe.score(record)
        pvalue = self.conformal_pvalue(score)
        evidence = max(
            0.0,
            -math.log(max(pvalue, self.config.pvalue_floor))
            - self.config.drift,
        )
        self._cusum = max(0.0, self._cusum + evidence)
        if self._cooldown_remaining:
            self._cooldown_remaining -= 1

        if self._cusum >= self.config.threshold:
            self._streak += 1
        else:
            self._streak = 0

        boundary = self._streak >= self.config.persistence
        if boundary:
            self._cusum = 0.0
            self._streak = 0
            self._cooldown_remaining = self.config.cooldown

        reference_updated = False
        if (
            not boundary
            and self._cusum == 0.0
            and self._cooldown_remaining == 0
            and pvalue >= self.config.reference_update_pvalue
        ):
            self.probe.add_reference(
                record, capacity=self.config.reference_capacity
            )
            reference_updated = True

        step = record["step"] if isinstance(record, dict) else record.step
        return ConformalCUSUMEvent(
            step=step,
            score=score,
            pvalue=pvalue,
            cusum=self._cusum,
            boundary=boundary,
            reference_updated=reference_updated,
        )

"""Baseline-relative mutations of supported MuJoCo dynamics arrays."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from shift_dreamer.benchmark.schedule import SUPPORTED_FACTORS


class PhysicsShiftController:
    def __init__(self, physics: Any) -> None:
        model = physics.model
        self._targets: dict[str, np.ndarray] = {
            "mass": np.asarray(model.body_mass),
            "friction": np.asarray(model.geom_friction),
            "gravity": np.asarray(model.opt.gravity),
            "actuator_gain": np.asarray(model.actuator_gainprm),
        }
        self._baselines = {
            factor: target.copy() for factor, target in self._targets.items()
        }

    def apply(self, factor: str, scale: float) -> None:
        if factor not in SUPPORTED_FACTORS:
            raise ValueError(f"unsupported shift factor: {factor}")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"scale must be finite and positive: {scale}")
        self.restore()
        self._targets[factor][...] = self._baselines[factor] * scale

    def restore(self) -> None:
        for factor, target in self._targets.items():
            target[...] = self._baselines[factor]

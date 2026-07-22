"""Oracle-isolated environment wrapper for deterministic DMC shifts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from shift_dreamer.benchmark.physics import PhysicsShiftController
from shift_dreamer.benchmark.schedule import ShiftSchedule, schedule_digest


def find_dmc_physics(env: object) -> Any:
    pending = [env]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in visited:
            continue
        visited.add(identity)
        dmenv = getattr(current, "_dmenv", None)
        physics = getattr(dmenv, "physics", None)
        if physics is not None:
            return physics
        for attribute in ("_env", "env"):
            nested = getattr(current, attribute, None)
            if nested is not None:
                pending.append(nested)
    raise ValueError("DMC physics not found in environment wrapper chain")


class ShiftedEnv:
    def __init__(
        self,
        env: Any,
        schedule: ShiftSchedule,
        oracle_path: Path,
    ) -> None:
        self._env = env
        self._schedule = schedule
        self._schedule_digest = schedule_digest(schedule)
        self._controller = PhysicsShiftController(find_dmc_physics(env))
        self._oracle_path = oracle_path
        self._oracle_path.parent.mkdir(parents=True, exist_ok=True)
        self._oracle_path.touch(exist_ok=False)
        self._call = 0
        self._step = 0

    @property
    def obs_space(self) -> Any:
        return self._env.obs_space

    @property
    def act_space(self) -> Any:
        return self._env.act_space

    def step(self, action: Mapping[str, Any]) -> Any:
        reset = bool(np.asarray(action.get("reset", False)).any())
        if reset:
            observation = self._env.step(action)
            self._write_record(
                {
                    "call": self._call,
                    "reset": True,
                    "next_step": self._step,
                    "schedule": self._schedule.name,
                    "schedule_digest": self._schedule_digest,
                }
            )
            self._call += 1
            return observation

        state = self._schedule.state(self._step)
        self._controller.apply(state.factor, state.scale)
        observation = self._env.step(action)
        record = {
            "call": self._call,
            "reset": False,
            **asdict(state),
            "schedule": self._schedule.name,
            "schedule_digest": self._schedule_digest,
        }
        self._write_record(record)
        self._call += 1
        self._step += 1
        return observation

    def _write_record(self, record: dict[str, Any]) -> None:
        with self._oracle_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            )
            if record.get("boundary"):
                stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

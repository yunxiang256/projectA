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
        trajectory_path: Path | None = None,
    ) -> None:
        self._env = env
        self._schedule = schedule
        self._schedule_digest = schedule_digest(schedule)
        self._controller = PhysicsShiftController(find_dmc_physics(env))
        self._oracle_path = oracle_path
        self._oracle_path.parent.mkdir(parents=True, exist_ok=True)
        self._oracle_path.touch(exist_ok=False)
        self._trajectory_path = trajectory_path
        if self._trajectory_path is not None:
            self._trajectory_path.parent.mkdir(parents=True, exist_ok=True)
            self._trajectory_path.touch(exist_ok=False)
        self._previous_state: list[float] | None = None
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
            self._previous_state = self._proprio(observation)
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
        previous_state = self._previous_state
        observation = self._env.step(action)
        current_state = self._proprio(observation)
        if (
            self._trajectory_path is not None
            and previous_state is not None
            and current_state is not None
        ):
            self._write_trajectory(
                {
                    "step": self._step,
                    "reset": False,
                    "state": previous_state,
                    "action": self._action_vector(action),
                    "next_state": current_state,
                }
            )
        self._previous_state = current_state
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

    @staticmethod
    def _proprio(observation: Mapping[str, Any]) -> list[float] | None:
        if "position" not in observation or "velocity" not in observation:
            return None
        values = np.concatenate(
            [
                np.asarray(observation["position"], dtype=np.float32).reshape(-1),
                np.asarray(observation["velocity"], dtype=np.float32).reshape(-1),
            ]
        )
        if not np.isfinite(values).all():
            raise ValueError("non-finite proprioception")
        return values.tolist()

    @staticmethod
    def _action_vector(action: Mapping[str, Any]) -> list[float]:
        values = []
        for key in sorted(action):
            if key == "reset":
                continue
            value = np.asarray(action[key], dtype=np.float32).reshape(-1)
            if not np.isfinite(value).all():
                raise ValueError("non-finite action")
            values.extend(value.tolist())
        return values

    def _write_trajectory(self, record: dict[str, Any]) -> None:
        assert self._trajectory_path is not None
        with self._trajectory_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(record, sort_keys=True, separators=(",", ":"))
                + "\n"
            )

    def _write_record(self, record: dict[str, Any]) -> None:
        with self._oracle_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            )
            if record.get("boundary"):
                stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

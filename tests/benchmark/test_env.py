import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shift_dreamer.benchmark.env import ShiftedEnv, find_dmc_physics
from shift_dreamer.benchmark.schedule import abrupt_schedule


class FakeDMC:
    obs_space = {"observation": "space"}
    act_space = {"action": "space", "reset": "space"}

    def __init__(self) -> None:
        model = SimpleNamespace(
            body_mass=np.array([0.0, 1.0, 2.0]),
            geom_friction=np.ones((2, 3)),
            opt=SimpleNamespace(gravity=np.array([0.0, 0.0, -9.81])),
            actuator_gainprm=np.ones((2, 2)),
        )
        self._dmenv = SimpleNamespace(physics=SimpleNamespace(model=model))
        self.actions: list[dict[str, object]] = []

    def step(self, action: dict[str, object]) -> dict[str, object]:
        self.actions.append(action)
        return {"observation": len(self.actions)}


class FakeWrapper:
    def __init__(self, env: object) -> None:
        self.env = env

    @property
    def obs_space(self):
        return self.env.obs_space

    @property
    def act_space(self):
        return self.env.act_space

    def step(self, action):
        return self.env.step(action)


def test_shifted_env_keeps_oracle_metadata_out_of_observations(
    tmp_path: Path,
) -> None:
    base = FakeDMC()
    wrapped = FakeWrapper(FakeWrapper(base))
    env = ShiftedEnv(
        wrapped,
        abrupt_schedule("mass", shift_step=1, scale=1.5),
        tmp_path / "oracle.jsonl",
    )

    first = env.step({"action": 0.0, "reset": False})
    second = env.step({"action": 0.0, "reset": False})

    assert first == {"observation": 1}
    assert second == {"observation": 2}
    assert env.obs_space == wrapped.obs_space
    assert env.act_space == wrapped.act_space
    assert all("shift" not in key for key in first)
    np.testing.assert_allclose(base._dmenv.physics.model.body_mass, [0, 1.5, 3])


def test_reset_does_not_advance_or_reset_continual_clock(tmp_path: Path) -> None:
    base = FakeDMC()
    env = ShiftedEnv(
        FakeWrapper(base),
        abrupt_schedule("mass", shift_step=1, scale=1.5),
        tmp_path / "oracle.jsonl",
    )

    env.step({"action": 0.0, "reset": False})
    env.step({"action": 0.0, "reset": True})
    env.step({"action": 0.0, "reset": False})

    records = [
        json.loads(line)
        for line in (tmp_path / "oracle.jsonl").read_text().splitlines()
    ]
    assert [record["call"] for record in records] == [0, 1, 2]
    assert [record["reset"] for record in records] == [False, True, False]
    transitions = [record for record in records if not record["reset"]]
    assert [record["step"] for record in transitions] == [0, 1]
    assert [record["regime_id"] for record in transitions] == [0, 1]
    assert [record["boundary"] for record in transitions] == [False, True]
    assert transitions[1]["factor"] == "mass"
    assert transitions[1]["scale"] == 1.5


def test_find_dmc_physics_rejects_unrelated_wrapper_chain() -> None:
    with pytest.raises(ValueError, match="DMC physics not found"):
        find_dmc_physics(FakeWrapper(SimpleNamespace()))

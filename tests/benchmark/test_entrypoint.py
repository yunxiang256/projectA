import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from shift_dreamer.benchmark.entrypoint import patch_upstream_make_env
from shift_dreamer.benchmark.schedule import (
    abrupt_schedule,
    schedule_from_config,
)


class FakeDMC:
    obs_space = {"observation": "space"}
    act_space = {"action": "space", "reset": "space"}

    def __init__(self) -> None:
        model = SimpleNamespace(
            body_mass=np.array([0.0, 1.0]),
            geom_friction=np.ones((1, 3)),
            opt=SimpleNamespace(gravity=np.array([0.0, 0.0, -9.81])),
            actuator_gainprm=np.ones((1, 2)),
        )
        self._dmenv = SimpleNamespace(physics=SimpleNamespace(model=model))

    def step(self, _action):
        return {"observation": 1}


def test_schedule_config_round_trip() -> None:
    schedule = abrupt_schedule("mass", 1000, 1.5)

    assert schedule_from_config(schedule.to_config()) == schedule


def test_patch_wraps_each_environment_with_distinct_oracle_file(
    tmp_path: Path,
) -> None:
    module = SimpleNamespace(make_env=lambda _config, _index, **_kw: FakeDMC())
    schedule = abrupt_schedule("mass", 10, 1.5)
    patch_upstream_make_env(module, schedule, tmp_path)

    first = module.make_env(SimpleNamespace(), 0)
    second = module.make_env(SimpleNamespace(), 0)
    first.step({"action": 0.0, "reset": False})
    second.step({"action": 0.0, "reset": False})

    paths = sorted((tmp_path / "oracle").glob("*.jsonl"))
    assert [path.name for path in paths] == [
        "env000-instance000.jsonl",
        "env000-instance001.jsonl",
    ]
    assert json.loads(paths[0].read_text())["schedule_digest"]

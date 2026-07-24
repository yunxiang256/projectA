import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shift_dreamer.benchmark.entrypoint import (
    detector_config_from_file,
    patch_upstream_make_agent,
    patch_upstream_make_env,
    patch_upstream_make_replay,
    router_config_from_file,
    shadow_config_from_file,
    shift_sensitive_config_from_file,
)
from shift_dreamer.benchmark.schedule import (
    abrupt_schedule,
    schedule_from_config,
)
from shift_dreamer.boundary_replay import BoundaryAwareReplay
from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.router import RouterConfig
from shift_dreamer.shadow_reference import ShadowConfig
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig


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


def test_patch_upstream_make_agent_is_opt_in_and_restores_class(
    tmp_path: Path,
) -> None:
    original_class = type("OriginalAgent", (), {})
    agent_module = SimpleNamespace(Agent=original_class)
    seen = {}

    def make_agent(_config):
        seen["class"] = agent_module.Agent
        return object()

    module = SimpleNamespace(make_agent=make_agent)
    detector_config = DetectorConfig(warmup_steps=3)
    patch_upstream_make_agent(
        module,
        agent_module,
        detector_config,
        tmp_path / "events.jsonl",
    )

    wrapped = module.make_agent(SimpleNamespace())

    assert isinstance(wrapped, DetectingAgent)
    assert wrapped._router_config is None
    assert seen["class"] is not original_class
    assert agent_module.Agent is original_class


def test_patch_upstream_make_agent_restores_class_on_error(tmp_path: Path) -> None:
    original_class = type("OriginalAgent", (), {})
    agent_module = SimpleNamespace(Agent=original_class)

    def make_agent(_config):
        raise RuntimeError("construction failed")

    module = SimpleNamespace(make_agent=make_agent)
    patch_upstream_make_agent(
        module,
        agent_module,
        DetectorConfig(),
        tmp_path / "events.jsonl",
    )

    try:
        module.make_agent(SimpleNamespace())
    except RuntimeError as error:
        assert str(error) == "construction failed"
    else:
        raise AssertionError("expected construction failure")
    assert agent_module.Agent is original_class


def test_shadow_config_file_is_exact(tmp_path: Path) -> None:
    path = tmp_path / "shadow.json"
    raw = {
        "enabled": True,
        "sync_interval": 20,
        "freeze_probability": 0.25,
        "rebaseline_dwell": 10,
        "epsilon": 1e-6,
    }
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert shadow_config_from_file(path) == ShadowConfig(**raw)


def test_detector_config_file_accepts_legacy_and_expanded_schemas(
    tmp_path: Path,
) -> None:
    legacy = {
        "warmup_steps": 10,
        "threshold": 6.0,
        "drift": 0.5,
        "min_dwell": 20,
        "cooldown": 30,
        "hysteresis": 0.5,
        "min_zscore": 2.0,
        "persistence": 3,
        "two_sided": False,
    }
    path = tmp_path / "detector.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert detector_config_from_file(path) == DetectorConfig(**legacy)

    expanded = {
        **legacy,
        "slow_enabled": True,
        "slow_window": 16,
        "slow_threshold": 5.0,
        "slow_drift": 0.2,
        "slow_min_zscore": 0.3,
        "slow_persistence": 2,
    }
    path.write_text(json.dumps(expanded), encoding="utf-8")
    assert detector_config_from_file(path) == DetectorConfig(**expanded)

    path.write_text(json.dumps({**legacy, "slow_enabled": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="detector config"):
        detector_config_from_file(path)


def test_router_config_file_is_exact_and_runtime_top_k_is_bounded(
    tmp_path: Path,
) -> None:
    path = tmp_path / "adapter.json"
    raw = {
        "capacity": 8,
        "top_k": 2,
        "context_dim": 3,
        "rank": 8,
        "novelty_threshold": 0.2,
        "temperature": 1.0,
    }
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert router_config_from_file(path) == RouterConfig(**raw)

    raw["top_k"] = 3
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="at most two"):
        router_config_from_file(path)


def test_shift_sensitive_config_file_is_exact(tmp_path: Path) -> None:
    path = tmp_path / "shift_sensitive.json"
    raw = {
        "enabled": True,
        "transition_weight": 0.1,
        "delta_weight": 0.05,
        "hidden_dim": 16,
        "rank": 4,
    }
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert shift_sensitive_config_from_file(path) == ShiftSensitiveConfig(**raw)

    path.write_text(json.dumps({**raw, "unknown": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="shift-sensitive config"):
        shift_sensitive_config_from_file(path)

    path.write_text(json.dumps({**raw, "enabled": "false"}), encoding="utf-8")
    with pytest.raises(ValueError, match="enabled"):
        shift_sensitive_config_from_file(path)

    path.write_text(json.dumps({**raw, "enabled": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="enabled"):
        shift_sensitive_config_from_file(path)



def test_shift_sensitive_config_file_accepts_legacy_and_extended_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shift_sensitive.json"
    legacy = {
        "enabled": True,
        "transition_weight": 0.1,
        "delta_weight": 0.05,
        "hidden_dim": 16,
        "rank": 0,
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert shift_sensitive_config_from_file(path).horizons == (1, 3)

    extended = {
        **legacy,
        "physics_weight": 0.2,
        "multi_step_weight": 0.1,
        "horizons": [1, 5],
        "normalization_epsilon": 0.001,
    }
    path.write_text(json.dumps(extended), encoding="utf-8")
    assert shift_sensitive_config_from_file(path).horizons == (1, 5)

    path.write_text(json.dumps({**extended, "unknown": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="shift-sensitive config"):
        shift_sensitive_config_from_file(path)


def test_patch_upstream_make_agent_enables_shift_sensitive_wrapper(
    tmp_path: Path,
) -> None:
    original_class = type("OriginalAgent", (), {})
    agent_module = SimpleNamespace(Agent=original_class)
    seen = {}

    def make_agent(_config):
        seen["class"] = agent_module.Agent
        return object()

    module = SimpleNamespace(make_agent=make_agent)
    patch_upstream_make_agent(
        module,
        agent_module,
        DetectorConfig(),
        tmp_path / "events.jsonl",
        shift_sensitive_config=ShiftSensitiveConfig(enabled=True),
    )
    module.make_agent(SimpleNamespace(random_agent=False))

    assert "ShiftSensitive" in seen["class"].__name__


def test_patch_upstream_make_replay_wraps_train_only() -> None:
    created = []

    def make_replay(_config, folder, mode="train"):
        replay = SimpleNamespace(folder=folder, mode=mode)
        created.append(replay)
        return replay

    module = SimpleNamespace(make_replay=make_replay)
    patch_upstream_make_replay(module, max_attempts=7)

    train = module.make_replay(SimpleNamespace(), "replay", "train")
    report = module.make_replay(SimpleNamespace(), "report", "report")

    assert isinstance(train, BoundaryAwareReplay)
    assert train.max_attempts == 7
    assert report is created[1]


def test_patch_upstream_make_replay_restores_factory_on_error() -> None:
    def make_replay(_config, _folder, mode="train"):
        del mode
        raise RuntimeError("construction failed")

    module = SimpleNamespace(make_replay=make_replay)
    patch_upstream_make_replay(module)

    with pytest.raises(RuntimeError, match="construction failed"):
        module.make_replay(SimpleNamespace(), "replay")
    assert module.make_replay is make_replay


def test_patch_upstream_make_agent_enables_router_explicitly(tmp_path: Path) -> None:
    original_class = type("OriginalAgent", (), {})
    agent_module = SimpleNamespace(Agent=original_class)
    module = SimpleNamespace(make_agent=lambda _config: object())
    router_config = RouterConfig(capacity=2, top_k=2, context_dim=3)

    patch_upstream_make_agent(
        module,
        agent_module,
        DetectorConfig(),
        tmp_path / "events.jsonl",
        router_config=router_config,
    )
    wrapped = module.make_agent(SimpleNamespace(random_agent=False))

    assert isinstance(wrapped, DetectingAgent)
    assert wrapped._router_config == router_config


def test_patch_upstream_make_agent_accepts_latent_artifact_dir(
    tmp_path: Path,
) -> None:
    original_class = type("OriginalAgent", (), {})
    agent_module = SimpleNamespace(Agent=original_class)
    module = SimpleNamespace(make_agent=lambda _config: object())
    latent_dir = tmp_path / "latent"

    patch_upstream_make_agent(
        module,
        agent_module,
        DetectorConfig(),
        tmp_path / "events.jsonl",
        latent_artifact_dir=latent_dir,
    )
    wrapped = module.make_agent(SimpleNamespace(random_agent=False))

    assert isinstance(wrapped, DetectingAgent)


def test_patch_upstream_make_agent_accepts_distributional_latent_artifact_dir(
    tmp_path: Path,
) -> None:
    original_class = type("OriginalAgent", (), {})
    agent_module = SimpleNamespace(Agent=original_class)
    module = SimpleNamespace(make_agent=lambda _config: object())
    artifact_dir = tmp_path / "latent-v3"

    patch_upstream_make_agent(
        module,
        agent_module,
        DetectorConfig(),
        tmp_path / "events.jsonl",
        distributional_latent_artifact_dir=artifact_dir,
    )
    wrapped = module.make_agent(SimpleNamespace(random_agent=False))

    assert isinstance(wrapped, DetectingAgent)
    assert wrapped._distributional_latent_artifact_dir == artifact_dir

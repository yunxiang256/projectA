import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import elements
import numpy as np

from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.online_residuals import RESIDUAL_KEYS
from shift_dreamer.router import RouterConfig
from shift_dreamer.trainable_adapter import TrainableAdapterConfig
from shift_dreamer.trainable_agent import (
    dense_route_from_sparse,
    make_trainable_agent_class,
)

sys.path.insert(
    0, str(Path(__file__).parents[1] / "third_party" / "dreamerv3_upstream")
)
upstream_rssm = importlib.import_module("dreamerv3.rssm")


class RouteRecordingAgent:
    def __init__(self) -> None:
        self.routes: list[np.ndarray] = []
        self.calls = 0

    def init_policy(self, batch_size: int) -> tuple[object, ...]:
        return (
            np.zeros((batch_size, 1), np.float32),
            {"adapter_route": np.zeros((batch_size, 2), np.float32)},
            np.zeros((batch_size, 1), np.float32),
            {"action": np.zeros((batch_size, 1), np.float32)},
        )

    def policy(self, carry, obs, mode="train"):
        del mode
        self.calls += 1
        del obs
        self.routes.append(np.asarray(carry[1]["adapter_route"]).copy())
        residuals = np.zeros(2, np.float32)
        return carry, {}, {key: residuals.copy() for key in RESIDUAL_KEYS}

    def save(self) -> dict[str, object]:
        return {"calls": self.calls}

    def load(self, data, regex=None) -> None:
        del regex
        self.calls = int(data["calls"])


def detector_config() -> DetectorConfig:
    return DetectorConfig(warmup_steps=0, threshold=1.0, drift=0.0)


def router_config() -> RouterConfig:
    return RouterConfig(capacity=2, top_k=2, context_dim=3)


def observations(first: bool) -> dict[str, np.ndarray]:
    return {"is_first": np.asarray([first, first], bool)}


def test_dense_route_from_sparse_is_static_and_normalized() -> None:
    result = dense_route_from_sparse(
        np.asarray([2, -1]), np.asarray([1.0, 0.0]), capacity=3
    )
    np.testing.assert_array_equal(result, np.asarray([0.0, 0.0, 1.0]))


def test_detecting_agent_injects_used_route_and_records_dense_replay(
    tmp_path,
) -> None:
    inner = RouteRecordingAgent()
    facade = DetectingAgent(
        inner,
        detector_config(),
        tmp_path / "events.jsonl",
        router_config=router_config(),
        trainable_adapters=True,
    )
    carry = facade.init_policy(2)

    carry, _, first = facade.policy(carry, observations(True))
    carry, _, second = facade.policy(carry, observations(False))
    facade.policy(carry, observations(False))

    np.testing.assert_array_equal(inner.routes[0], np.zeros((2, 2), np.float32))
    np.testing.assert_array_equal(inner.routes[1], np.zeros((2, 2), np.float32))
    np.testing.assert_array_equal(
        inner.routes[2], np.ones((2, 2), np.float32) * np.asarray([1.0, 0.0])
    )
    np.testing.assert_array_equal(second["adapter/route"], inner.routes[1])
    np.testing.assert_array_equal(first["adapter/route"], inner.routes[0])


def test_detecting_agent_checkpoint_restores_current_route(tmp_path) -> None:
    first_inner = RouteRecordingAgent()
    first = DetectingAgent(
        first_inner,
        detector_config(),
        tmp_path / "first.jsonl",
        router_config=router_config(),
        trainable_adapters=True,
    )
    carry = first.init_policy(2)
    carry, _, _ = first.policy(carry, observations(True))
    first.policy(carry, observations(False))
    saved = first.save()

    second_inner = RouteRecordingAgent()
    second = DetectingAgent(
        second_inner,
        detector_config(),
        tmp_path / "second.jsonl",
        router_config=router_config(),
        trainable_adapters=True,
    )
    second.load(saved)
    second_carry = second.init_policy(2)
    second.policy(second_carry, observations(False))

    np.testing.assert_array_equal(
        second_inner.routes[0], np.ones((2, 2), np.float32) * np.asarray([1, 0])
    )


def test_trainable_agent_replaces_dyn_and_optimizer_module() -> None:
    act_space = {"action": elements.Space(np.float32, (2,))}
    dyn_kwargs = {
        "deter": 8, "hidden": 16, "stoch": 2, "classes": 4,
        "blocks": 2, "dynlayers": 1, "imglayers": 1, "obslayers": 1,
    }

    class BaseAgent:
        def __init__(self, _obs_space, act_space, config) -> None:
            self.act_space = act_space
            self.config = config
            self.dyn = upstream_rssm.RSSM(
                act_space, **dyn_kwargs, name="dyn"
            )
            self.modules = [self.dyn]
            self.opt = SimpleNamespace(modules=self.modules)

    class DynConfig(dict):
        typ = "rssm"

    config = SimpleNamespace(
        dyn=DynConfig(rssm=dyn_kwargs),
        replay_context=1,
    )
    derived = make_trainable_agent_class(
        BaseAgent,
        upstream_rssm,
        TrainableAdapterConfig(capacity=2, feature_dim=8, rank=2),
    )
    instance = derived({}, act_space, config)

    assert instance.dyn.__class__.__name__ == "TrainableRSSM"
    assert instance.opt.modules[0] is instance.dyn

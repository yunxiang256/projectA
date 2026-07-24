import json
from pathlib import Path

import numpy as np
import pytest

from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.latent_transition import load_latent_records
from shift_dreamer.online_residuals import (
    LATENT_OUTPUT_KEYS,
    LATENT_SCALAR_OUTPUT_KEYS,
    PRIOR_RESIDUAL_KEYS,
    RESIDUAL_KEYS,
)
from shift_dreamer.router import RouterConfig


class FakeInnerAgent:
    def __init__(self) -> None:
        self.calls = 0
        self.loaded = None

    def init_policy(self, batch_size: int) -> tuple[object, ...]:
        return (np.zeros((batch_size, 1), np.float32),)

    def policy(self, carry, _obs, mode="train"):
        del mode
        self.calls += 1
        if self.calls == 1:
            dynamics = np.zeros(2, np.float32)
        elif self.calls == 2:
            dynamics = np.array([10.0, 0.0], np.float32)
        else:
            dynamics = np.array([10.0, 10.0], np.float32)
        return carry, {}, {
            key: dynamics.copy() for key in RESIDUAL_KEYS
        }

    def save(self) -> dict[str, object]:
        return {"inner": self.calls}

    def load(self, data, regex=None) -> None:
        self.loaded = (data, regex)


def observations(first: list[bool]) -> dict[str, np.ndarray]:
    return {"is_first": np.asarray(first, bool)}


def config() -> DetectorConfig:
    return DetectorConfig(
        warmup_steps=0,
        threshold=1.0,
        drift=0.0,
        min_dwell=1,
        cooldown=10,
        min_zscore=0.0,
        persistence=1,
    )


def test_facade_uses_prior_prediction_residuals_for_detection() -> None:
    outputs = {
        key: np.full(2, 1.0, np.float32) for key in RESIDUAL_KEYS
    }
    outputs.update(
        {
            key: np.full(2, 7.0, np.float32)
            for key in PRIOR_RESIDUAL_KEYS
        }
    )

    values = DetectingAgent._residual_batches(outputs, batch_size=2)

    for channel in ("dynamics", "observation", "reward"):
        np.testing.assert_allclose(values[channel], 7.0)


def router_config() -> RouterConfig:
    return RouterConfig(
        capacity=2, top_k=2, context_dim=3, novelty_threshold=0.2
    )


def test_facade_tracks_independent_boundaries_and_preserves_regime_on_reset(
    tmp_path: Path,
) -> None:
    inner = FakeInnerAgent()
    facade = DetectingAgent(inner, config(), tmp_path / "events.jsonl")
    carry = facade.init_policy(2)

    carry, _, first_out = facade.policy(carry, observations([True, True]))
    assert first_out["detector/boundary"].tolist() == [False, False]
    assert not any(key.startswith("adapter/") for key in first_out)

    carry, _, second_out = facade.policy(carry, observations([False, False]))
    assert second_out["detector/boundary"].tolist() == [True, False]
    assert second_out["detector/step"].tolist() == [0, 0]
    assert second_out["detector/regime"].tolist() == [1, 0]

    _, _, reset_out = facade.policy(carry, observations([True, True]))
    assert reset_out["detector/boundary"].tolist() == [False, False]
    assert reset_out["detector/regime"].tolist() == [1, 0]

    records = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert len(records) == 2
    assert set(records[0]) == {
        "step", "env_index", "residuals", "change_probability",
        "dominant_channel", "boundary", "regime", "diagnostics",
    }
    assert not any(
        forbidden in json.dumps(records)
        for forbidden in ("oracle", "factor", "scale", "schedule")
    )



def test_facade_latent_artifact_preserves_vectors_and_optional_reward(
    tmp_path: Path,
) -> None:
    inner = FakeInnerAgent()
    latent = {
        "latent/posterior": np.array([[0.1, 0.2]], np.float32),
        "latent/action": np.array([[0.3]], np.float32),
        "latent/prior_next": np.array([[0.4, 0.5]], np.float32),
        "latent/posterior_next": np.array([[0.7, 0.3]], np.float32),
        "latent/reward_error": np.array([0.2], np.float32),
    }

    def policy(carry, _obs, mode="train"):
        del mode
        return carry, {}, {
            **{key: np.zeros(1, np.float32) for key in RESIDUAL_KEYS},
            **{key: latent[key] for key in LATENT_OUTPUT_KEYS},
            **{key: latent[key] for key in LATENT_SCALAR_OUTPUT_KEYS},
        }

    inner.policy = policy
    facade = DetectingAgent(
        inner,
        config(),
        tmp_path / "events.jsonl",
        latent_artifact_dir=tmp_path / "latent",
    )
    carry = facade.init_policy(1)
    carry, _, _ = facade.policy(carry, observations([True]))
    facade.policy(carry, observations([False]))
    facade.close()

    records = load_latent_records(tmp_path / "latent" / "env000-instance000.jsonl")
    assert [record.step for record in records] == [0]
    assert records[0].posterior == pytest.approx((0.1, 0.2))
    assert records[0].action == pytest.approx((0.3,))
    assert records[0].reward_error == pytest.approx(0.2)


def test_facade_checkpoint_round_trip_restores_detector_state(tmp_path: Path) -> None:
    first = DetectingAgent(FakeInnerAgent(), config(), tmp_path / "first.jsonl")
    carry = first.init_policy(2)
    carry, _, _ = first.policy(carry, observations([True, True]))
    first.policy(carry, observations([False, False]))
    saved = first.save()

    second_inner = FakeInnerAgent()
    second = DetectingAgent(second_inner, config(), tmp_path / "second.jsonl")
    second.load(saved)
    second.init_policy(2)

    assert second_inner.loaded == ({"inner": 2}, None)
    assert second.save()["shift_detector"] == saved["shift_detector"]


def test_facade_checkpoint_round_trip_restores_router_state(tmp_path: Path) -> None:
    first_inner = FakeInnerAgent()
    first = DetectingAgent(
        first_inner,
        config(),
        tmp_path / "first.jsonl",
        router_config=router_config(),
    )
    first_carry = first.init_policy(2)
    first_carry, _, _ = first.policy(first_carry, observations([True, True]))
    first.policy(first_carry, observations([False, False]))
    saved = first.save()

    second_inner = FakeInnerAgent()
    second = DetectingAgent(
        second_inner,
        config(),
        tmp_path / "second.jsonl",
        router_config=router_config(),
    )
    second.load(saved)
    second_carry = second.init_policy(2)

    shift_state = saved["shift_detector"]
    assert isinstance(shift_state, dict)
    assert len(shift_state["routers"]) == 2
    assert second.save()["shift_detector"] == shift_state

    second_inner.calls = first_inner.calls
    _, _, first_output = first.policy(first_carry, observations([False, False]))
    _, _, second_output = second.policy(
        second_carry, observations([False, False])
    )
    for key in ("adapter/id_0", "adapter/id_1", "adapter/event"):
        assert second_output[key].tolist() == first_output[key].tolist()


def test_facade_rejects_router_checkpoint_batch_mismatch(tmp_path: Path) -> None:
    facade = DetectingAgent(
        FakeInnerAgent(), config(), tmp_path / "first.jsonl", router_config()
    )
    facade.init_policy(2)
    saved = facade.save()
    shift_state = saved["shift_detector"]
    assert isinstance(shift_state, dict)
    shift_state["routers"] = shift_state["routers"][:1]

    restored = DetectingAgent(
        FakeInnerAgent(), config(), tmp_path / "second.jsonl", router_config()
    )
    restored.load(saved)
    with pytest.raises(ValueError, match="router batch size"):
        restored.init_policy(2)


def test_facade_accepts_checkpoint_created_before_policy_initialization(
    tmp_path: Path,
) -> None:
    facade = DetectingAgent(
        FakeInnerAgent(), config(), tmp_path / "events.jsonl"
    )
    facade.load(
        {
            "base_agent": {"inner": 0},
            "shift_detector": {
                "version": 1,
                "steps": [],
                "regimes": [],
                "detectors": [],
                "routers": None,
                "current_route": None,
            },
        }
    )

    facade.init_policy(2)

    assert facade.save()["shift_detector"]["steps"] == [-1, -1]


def test_facade_rejects_residual_batch_shape(tmp_path: Path) -> None:
    inner = FakeInnerAgent()
    facade = DetectingAgent(inner, config(), tmp_path / "events.jsonl")
    carry = facade.init_policy(2)
    inner.policy = lambda carry, _obs, mode="train": (
        carry,
        {},
        {key: np.zeros((2, 1), np.float32) for key in RESIDUAL_KEYS},
    )

    try:
        facade.policy(carry, observations([False, False]))
    except ValueError as error:
        assert str(error) == "residual batches must be scalar per environment"
    else:
        raise AssertionError("expected scalar residual validation")


def test_facade_emits_oracle_free_adapter_route(tmp_path: Path) -> None:
    facade = DetectingAgent(
        FakeInnerAgent(),
        config(),
        tmp_path / "events.jsonl",
        router_config=router_config(),
        adapter_dir=tmp_path / "adapter",
    )
    carry = facade.init_policy(2)
    carry, _, _ = facade.policy(carry, observations([True, True]))
    _, _, output = facade.policy(carry, observations([False, False]))

    assert output["adapter/id_0"].tolist() == [0, 0]
    assert output["adapter/id_1"].tolist() == [-1, -1]
    assert output["adapter/weight_0"].tolist() == [1.0, 1.0]
    assert output["adapter/event"].tolist() == [1, 1]

    records = [
        json.loads(line)
        for line in (tmp_path / "adapter" / "events.jsonl").read_text().splitlines()
    ]
    assert len(records) == 2
    assert set(records[0]) == {
        "step", "env_index", "adapter_ids", "weights",
        "event", "confidence",
    }
    assert records[0]["event"]["event"] == "allocate"

    facade.policy(carry, observations([False, False]))
    facade.policy(carry, observations([False, False]))
    state = json.loads((tmp_path / "adapter" / "state.json").read_text())
    assert state["routers"] == [
        router.state_dict() for router in facade._routers
    ]
    assert state["version"] == 1
    assert state["config"]["rank"] == router_config().rank
    assert len(state["routers"]) == 2
    encoded = json.dumps({"events": records, "state": state}).lower()
    assert not any(
        term in encoded for term in ("oracle", "factor", "scale", "schedule")
    )

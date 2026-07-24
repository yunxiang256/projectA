import json
from types import SimpleNamespace

import numpy as np
import pytest

from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.online_residuals import PRIOR_RESIDUAL_KEYS, RESIDUAL_KEYS
from shift_dreamer.shadow_reference import ShadowConfig, ShadowReference


class FakeShadowAgent:
    def __init__(self) -> None:
        self.policy_params = {"weight": np.array([1.0], np.float32)}
        self.calls = 0

    def init_policy(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, 1), np.float32)

    def shadow_policy(self, params, carry, obs, mode):
        del mode
        self.calls += 1
        batch_size = len(obs["is_first"])
        base = float(params["weight"][0])
        outputs = {
            key: np.full(batch_size, base + index, np.float32)
            for index, key in enumerate(PRIOR_RESIDUAL_KEYS)
        }
        return carry + 1, outputs


def test_shadow_contrast_is_signed_and_finite() -> None:
    reference = ShadowReference(
        FakeShadowAgent(), ShadowConfig(sync_interval=10, epsilon=1e-6)
    )

    contrast = reference.contrast_batches(
        {key: np.array([1.0, 2.0], np.float32) for key in PRIOR_RESIDUAL_KEYS},
        {key: np.array([3.0, 1.0], np.float32) for key in PRIOR_RESIDUAL_KEYS},
    )

    assert set(contrast) == {"dynamics", "observation", "reward"}
    np.testing.assert_allclose(
        contrast["dynamics"], [np.log(3 / 1), np.log(1 / 2)], rtol=1e-5
    )
    assert all(np.isfinite(value).all() for value in contrast.values())


def test_shadow_freezes_and_rebaselines_after_boundary() -> None:
    reference = ShadowReference(
        FakeShadowAgent(),
        ShadowConfig(sync_interval=2, freeze_probability=0.5, rebaseline_dwell=2),
    )
    reference.init_policy(2)

    reference.before_policy(0, np.array([0.0, 0.0], np.float32))
    assert not reference.frozen
    reference.before_policy(2, np.array([0.6, 0.0], np.float32))
    assert reference.frozen

    event = SimpleNamespace(boundary=False, diagnostics={"armed": 1.0})
    reference.after_events([event, event])
    assert not reference.frozen


def test_shadow_state_round_trip_restores_control_state() -> None:
    reference = ShadowReference(FakeShadowAgent(), ShadowConfig())
    reference.init_policy(2)
    reference.before_policy(3, np.array([0.0, 0.0], np.float32))
    state = reference.state_dict()

    restored = ShadowReference(FakeShadowAgent(), ShadowConfig())
    restored.load_state_dict(state)
    restored.init_policy(2)

    restored_state = restored.state_dict()
    assert restored_state["sync_step"] == state["sync_step"]
    assert restored_state["frozen"] == state["frozen"]
    np.testing.assert_array_equal(
        restored_state["shadow_params"]["weight"], state["shadow_params"]["weight"]
    )


def test_shadow_rejects_agents_without_private_policy_contract() -> None:
    with pytest.raises(ValueError, match="shadow policy contract"):
        ShadowReference(object(), ShadowConfig()).init_policy(1)


def test_shadow_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="sync_interval"):
        ShadowConfig(sync_interval=0)


class FakeDetectingShadowAgent(FakeShadowAgent):
    def policy(self, carry, obs, mode="train"):
        del obs, mode
        outputs = {key: np.ones(1, np.float32) for key in RESIDUAL_KEYS}
        outputs.update(
            {key: np.ones(1, np.float32) for key in PRIOR_RESIDUAL_KEYS}
        )
        return carry, {}, outputs

    def save(self) -> dict[str, object]:
        return {"calls": self.calls}

    def load(self, data, regex=None) -> None:
        del regex
        self.calls = int(data["calls"])


def test_detecting_agent_uses_shadow_contrast_and_checkpoint(tmp_path) -> None:
    detector_config = DetectorConfig(
        warmup_steps=0, threshold=100.0, min_dwell=1, cooldown=10,
        min_zscore=0.0, persistence=1,
    )
    facade = DetectingAgent(
        FakeDetectingShadowAgent(),
        detector_config,
        tmp_path / "events.jsonl",
        shadow_config=ShadowConfig(sync_interval=10),
    )
    carry = facade.init_policy(1)
    carry, _, first = facade.policy(
        carry, {"is_first": np.array([True], bool)}
    )
    assert not first["detector/boundary"].any()
    facade.policy(carry, {"is_first": np.array([False], bool)})
    saved = facade.save()

    assert "shadow_reference" in saved
    records = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert records and set(records[0]["residuals"]) == {
        "dynamics", "observation", "reward"
    }
    assert not any(
        forbidden in json.dumps(records)
        for forbidden in ("oracle", "factor", "scale", "schedule")
    )

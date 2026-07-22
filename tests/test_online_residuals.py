from types import SimpleNamespace

import numpy as np
import pytest

from shift_dreamer.online_residuals import (
    ADAPTER_SPACE_SPECS,
    DETECTOR_SPACE_SPECS,
    RESIDUAL_KEYS,
    dynamics_residual,
    feature_tensor,
    make_residual_agent_class,
    observation_residual,
    reward_residual,
)


class FakeOutput:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def loss(self, _target: object) -> np.ndarray:
        return self.values


class FakeDistribution:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def kl(self, _other: object) -> np.ndarray:
        return self.values


class FakeDynamics:
    stoch = 2

    def _prior(self, _deter: object) -> np.ndarray:
        return np.zeros((2, 1), np.float32)

    def _dist(self, _logits: object) -> FakeDistribution:
        return FakeDistribution(np.array([4.0, 8.0], np.float32))


class FakeRewardHead:
    def __call__(self, _features: object, _bdims: int) -> FakeOutput:
        return FakeOutput(np.array([3.0, 5.0], np.float32))


class BaseAgent:
    @property
    def ext_space(self) -> dict[str, object]:
        return {"base/extra": object()}

    @property
    def policy_keys(self) -> str:
        return r"^(enc|dyn|dec|pol)/"


def observations() -> dict[str, np.ndarray]:
    return {
        "vector": np.zeros((2, 4), np.float32),
        "image": np.zeros((2, 2, 3, 1), np.uint8),
    }


def test_dynamics_residual_is_mean_kl_per_stochastic_factor() -> None:
    result = dynamics_residual(FakeDynamics(), {"deter": 0, "logit": 0})

    np.testing.assert_allclose(result, np.array([2.0, 4.0], np.float32))


def test_observation_residual_is_mean_nll_per_element() -> None:
    recons = {
        "vector": FakeOutput(np.array([8.0, 16.0], np.float32)),
        "image": FakeOutput(np.array([12.0, 24.0], np.float32)),
    }
    spaces = {
        "vector": SimpleNamespace(shape=(4,), dtype=np.float32),
        "image": SimpleNamespace(shape=(2, 3, 1), dtype=np.uint8),
    }

    result = observation_residual(recons, observations(), spaces)

    np.testing.assert_allclose(result, np.array([2.0, 4.0], np.float32))


def test_reward_residual_uses_posterior_reward_nll() -> None:
    result = reward_residual(FakeRewardHead(), object(), np.zeros((2,)))

    np.testing.assert_allclose(result, np.array([3.0, 5.0], np.float32))


def test_feature_tensor_flattens_stochastic_classes() -> None:
    feat = {
        "deter": np.zeros((2, 3), np.float32),
        "stoch": np.zeros((2, 4, 5), np.float32),
    }

    result = feature_tensor(feat)

    assert result.shape == (2, 23)


def test_residual_agent_extends_policy_and_replay_contract() -> None:
    residual_agent = make_residual_agent_class(BaseAgent)
    instance = object.__new__(residual_agent)
    spaces = instance.ext_space

    assert set(RESIDUAL_KEYS).issubset(spaces)
    assert set(DETECTOR_SPACE_SPECS).issubset(spaces)
    assert not any(key.startswith("adapter/") for key in spaces)
    assert "rew" in instance.policy_keys
    assert not any("oracle" in key for key in spaces)


def test_residual_agent_adds_adapter_spaces_only_when_enabled() -> None:
    residual_agent = make_residual_agent_class(
        BaseAgent, include_adapter_spaces=True
    )
    instance = object.__new__(residual_agent)

    assert set(ADAPTER_SPACE_SPECS).issubset(instance.ext_space)


def test_observation_residual_rejects_empty_reconstruction() -> None:
    with pytest.raises(ValueError, match="reconstruction outputs"):
        observation_residual({}, observations(), {})

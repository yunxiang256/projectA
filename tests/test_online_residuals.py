from types import SimpleNamespace

import numpy as np
import pytest

from shift_dreamer.online_residuals import (
    ADAPTER_SPACE_SPECS,
    DETECTOR_SPACE_SPECS,
    LATENT_OUTPUT_KEYS,
    LATENT_SCALAR_OUTPUT_KEYS,
    PRIOR_RESIDUAL_KEYS,
    RESIDUAL_KEYS,
    dynamics_residual,
    feature_tensor,
    make_residual_agent_class,
    observation_residual,
    prior_dynamics_residual,
    prior_feature,
    prior_reward_residual,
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


class ConfigSection(SimpleNamespace):
    """Mirror Dreamer config sections used by the production code."""

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)


def observations() -> dict[str, np.ndarray]:
    return {
        "vector": np.zeros((2, 4), np.float32),
        "image": np.zeros((2, 2, 3, 1), np.uint8),
    }


def test_dynamics_residual_is_mean_kl_per_stochastic_factor() -> None:
    result = dynamics_residual(FakeDynamics(), {"deter": 0, "logit": 0})

    np.testing.assert_allclose(result, np.array([2.0, 4.0], np.float32))


def test_observation_residual_prefers_prediction_mse_when_available() -> None:
    class PredictionOutput(FakeOutput):
        def pred(self) -> np.ndarray:
            return np.array([[1.0] * 4, [2.0] * 4], np.float32)

    result = observation_residual(
        {"vector": PredictionOutput(np.array([99.0, 99.0], np.float32))},
        {"vector": np.zeros((2, 4), np.float32)},
        {"vector": SimpleNamespace(shape=(4,), dtype=np.float32)},
    )

    np.testing.assert_allclose(result, np.array([1.0, 4.0], np.float32))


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


class FakePriorDynamics:
    def __init__(self) -> None:
        self.calls: list[tuple[object, object, int, object, bool]] = []

    def imagine(
        self, carry: object, action: object, length: int, training: object,
        single: bool = False,
    ) -> tuple[object, tuple[dict[str, np.ndarray], object]]:
        self.calls.append((carry, action, length, training, single))
        feat = {
            "deter": np.zeros((2, 3), np.float32),
            "stoch": np.zeros((2, 4, 5), np.float32),
            "logit": np.zeros((2, 4, 5), np.float32),
        }
        return carry, (feat, action)


def test_prior_dynamics_residual_compares_posterior_to_prior_feature() -> None:
    class ComparisonDynamics:
        stoch = 2

        def _dist(self, logits: np.ndarray) -> FakeDistribution:
            class DifferenceDistribution(FakeDistribution):
                def kl(self, other: object) -> np.ndarray:
                    assert isinstance(other, FakeDistribution)
                    return self.values - other.values

            return DifferenceDistribution(logits)

    result = prior_dynamics_residual(
        ComparisonDynamics(),
        {
            "deter": np.zeros((2, 2), np.float32),
            "stoch": np.array([[[4.0, 8.0]], [[2.0, 6.0]]], np.float32),
            "logit": np.array([4.0, 8.0], np.float32),
        },
        {
            "deter": np.zeros((2, 2), np.float32),
            "stoch": np.array([[[1.0, 2.0]], [[1.0, 2.0]]], np.float32),
            "logit": np.array([1.0, 2.0], np.float32),
        },
    )

    np.testing.assert_allclose(result, np.array([22.5, 8.5], np.float32))


def test_prior_feature_uses_previous_carry_and_action() -> None:
    dyn = FakePriorDynamics()
    carry = {"deter": np.ones((2, 3), np.float32)}
    action = {"move": np.ones((2, 1), np.float32)}

    result = prior_feature(dyn, carry, action)

    assert result["deter"].shape == (2, 3)
    assert dyn.calls == [(carry, action, 1, False, True)]


def test_prior_residual_agent_exposes_prior_prediction_keys() -> None:
    residual_agent = make_residual_agent_class(BaseAgent)
    instance = object.__new__(residual_agent)

    assert set(PRIOR_RESIDUAL_KEYS).issubset(instance.ext_space)


def test_prior_reward_residual_uses_prior_feature() -> None:
    result = prior_reward_residual(FakeRewardHead(), object(), np.zeros((2,)))

    np.testing.assert_allclose(result, np.array([3.0, 5.0], np.float32))


def test_residual_agent_adds_latent_outputs_only_when_enabled() -> None:
    residual_agent = make_residual_agent_class(BaseAgent, latent_enabled=True)
    instance = object.__new__(residual_agent)
    instance.config = SimpleNamespace(
        dyn=ConfigSection(
            typ="rssm", rssm={"deter": 2, "stoch": 3, "classes": 4}
        )
    )
    instance.act_space = {"action": SimpleNamespace(shape=(2,))}

    spaces = instance.ext_space

    assert set(LATENT_OUTPUT_KEYS).union(LATENT_SCALAR_OUTPUT_KEYS).issubset(spaces)

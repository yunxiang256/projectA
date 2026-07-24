from pathlib import Path
from types import SimpleNamespace

import numpy as np

from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.distributional_latent import load_distributional_records
from shift_dreamer.online_residuals import (
    DISTRIBUTIONAL_LATENT_OUTPUT_KEYS,
    RESIDUAL_KEYS,
    make_residual_agent_class,
)


class BaseAgent:
    @property
    def ext_space(self) -> dict[str, object]:
        return {}

    @property
    def policy_keys(self) -> str:
        return r"^(enc|dyn|dec|rew|pol)/"


class ConfigSection(SimpleNamespace):
    def __getitem__(self, key: str) -> object:
        return getattr(self, key)


def test_distributional_outputs_are_opt_in() -> None:
    disabled = object.__new__(make_residual_agent_class(BaseAgent))
    assert not set(DISTRIBUTIONAL_LATENT_OUTPUT_KEYS).intersection(disabled.ext_space)

    enabled = object.__new__(
        make_residual_agent_class(BaseAgent, distributional_latent_enabled=True)
    )
    enabled.config = SimpleNamespace(
        dyn=ConfigSection(
            typ="rssm", rssm={"deter": 2, "stoch": 2, "classes": 2}
        )
    )
    enabled.act_space = {"action": SimpleNamespace(shape=(1,))}
    assert set(DISTRIBUTIONAL_LATENT_OUTPUT_KEYS).issubset(enabled.ext_space)


def test_facade_writes_distributional_latent_records(tmp_path: Path) -> None:
    class Inner:
        def __init__(self) -> None:
            self.calls = 0

        def init_policy(self, batch_size: int) -> tuple[object, ...]:
            return (np.zeros((batch_size, 1), np.float32),)

        def policy(self, carry, _obs, mode="train"):
            del mode
            self.calls += 1
            values = {
                key: np.zeros(1, np.float32) for key in RESIDUAL_KEYS
            }
            values.update(
                {
                        "latent/posterior_deter": np.array(
                            [[0.1, 0.2]], np.float32
                        ),
                        "latent/action": np.array([[0.3]], np.float32),
                        "latent/prior_deter_next": np.array(
                            [[0.4, 0.5]], np.float32
                        ),
                        "latent/posterior_deter_next": np.array(
                            [[0.7, 0.3]], np.float32
                        ),
                        "latent/prior_logits_next": np.array(
                            [[[0.0, 1.0], [1.0, 0.0]]], np.float32
                        ),
                        "latent/posterior_logits_next": np.array(
                            [[[1.0, 0.0], [0.0, 1.0]]], np.float32
                        ),
                }
            )
            return carry, {}, values

    config = DetectorConfig(
        warmup_steps=0,
        threshold=1.0,
        drift=0.0,
        min_dwell=1,
        cooldown=10,
        min_zscore=0.0,
        persistence=1,
    )
    facade = DetectingAgent(
        Inner(),
        config,
        tmp_path / "events.jsonl",
        distributional_latent_artifact_dir=tmp_path / "latent-v3",
    )
    carry = facade.init_policy(1)
    carry, _, _ = facade.policy(carry, {"is_first": np.array([True])})
    facade.policy(carry, {"is_first": np.array([False])})
    facade.close()

    records = load_distributional_records(
        tmp_path / "latent-v3" / "env000-instance000.jsonl"
    )
    assert records[0].prior_logits_next[0] == (0.0, 1.0)

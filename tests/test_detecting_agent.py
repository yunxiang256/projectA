import json
from pathlib import Path

import numpy as np

from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.online_residuals import RESIDUAL_KEYS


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
    )


def test_facade_tracks_independent_boundaries_and_preserves_regime_on_reset(
    tmp_path: Path,
) -> None:
    inner = FakeInnerAgent()
    facade = DetectingAgent(inner, config(), tmp_path / "events.jsonl")
    carry = facade.init_policy(2)

    carry, _, first_out = facade.policy(carry, observations([True, True]))
    assert first_out["detector/boundary"].tolist() == [False, False]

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

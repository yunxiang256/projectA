import numpy as np
import pytest

from shift_dreamer.boundary_replay import BoundaryAwareReplay, ReplayBoundaryError


def sequence(boundaries, regimes):
    return {
        "detector/boundary": np.asarray([boundaries], bool),
        "detector/regime": np.asarray([regimes], np.int32),
        "value": np.zeros((1, len(regimes)), np.float32),
    }


class FakeReplay:
    def __init__(self, samples):
        self.samples = list(samples)
        self.added = []

    def sample(self, batch, mode="train"):
        assert batch == 1
        del mode
        return self.samples.pop(0)

    def add(self, step, worker=0):
        self.added.append((step, worker))

    def update(self, data):
        self.updated = data

    def save(self):
        return {"saved": True}

    def stats(self):
        return {"size": 1}

    def load(self, data=None, directory=None, amount=None):
        self.loaded = (data, directory, amount)


def test_replay_rejects_cross_boundary_then_returns_valid_sequence() -> None:
    inner = FakeReplay(
        [
            sequence([False, True, False], [0, 1, 1]),
            sequence([True, False, False], [1, 1, 1]),
        ]
    )
    replay = BoundaryAwareReplay(inner, max_attempts=2)

    result = replay.sample(1)

    np.testing.assert_array_equal(result["detector/boundary"], [[True, False, False]])
    assert inner.samples == []


def test_replay_rejects_mixed_regime() -> None:
    inner = FakeReplay([sequence([False, False], [0, 1])])
    replay = BoundaryAwareReplay(inner, max_attempts=1)

    with pytest.raises(ReplayBoundaryError, match="valid regime-safe sequence"):
        replay.sample(1)


def test_replay_delegates_mutations_and_rejects_oracle_keys() -> None:
    inner = FakeReplay([
        {
            **sequence([False, False], [0, 0]),
            "oracle/regime_id": np.zeros((1, 2), np.int32),
        }
    ])
    replay = BoundaryAwareReplay(inner)
    replay.add({"value": 1}, worker=2)
    replay.update({"value": 2})
    assert inner.added == [({"value": 1}, 2)]
    assert inner.updated == {"value": 2}

    with pytest.raises(ValueError, match="oracle metadata"):
        replay.sample(1)


def test_replay_state_is_versioned_and_reports_rejections() -> None:
    inner = FakeReplay([])
    replay = BoundaryAwareReplay(inner)
    replay.rejected_samples = 3

    state = replay.save()
    assert state == {
        "version": 1,
        "replay": {"saved": True},
        "rejected_samples": 3,
    }

    restored_inner = FakeReplay([])
    restored = BoundaryAwareReplay(restored_inner)
    restored.load(state)

    assert restored.rejected_samples == 3
    assert restored_inner.loaded == ({"saved": True}, None, None)
    assert restored.stats() == {"size": 1, "rejected_samples": 3}

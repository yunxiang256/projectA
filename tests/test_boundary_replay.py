import json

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

    def __len__(self):
        return 5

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


def test_replay_rejects_cross_boundary_then_returns_valid_sequence(
    tmp_path,
) -> None:
    inner = FakeReplay(
        [
            sequence([False, True, False], [0, 1, 1]),
            sequence([True, False, False], [1, 1, 1]),
        ]
    )
    artifact_path = tmp_path / "replay-state.json"
    replay = BoundaryAwareReplay(
        inner, max_attempts=2, artifact_path=artifact_path
    )

    result = replay.sample(1)

    np.testing.assert_array_equal(result["detector/boundary"], [[True, False, False]])
    assert inner.samples == []
    assert json.loads(artifact_path.read_text()) == {
        "version": 2,
        "max_attempts": 2,
        "accepted_samples": 1,
        "rejected_samples": 1,
        "rejection_reasons": {"cross_boundary": 1, "mixed_regime": 1},
    }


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


def test_replay_state_is_versioned_and_reports_rejections(tmp_path) -> None:
    inner = FakeReplay([])
    artifact_path = tmp_path / "replay-state.json"
    replay = BoundaryAwareReplay(inner, artifact_path=artifact_path)
    assert len(replay) == 5
    replay.rejected_samples = 3
    replay.accepted_samples = 4
    replay.rejection_reasons = {"cross_boundary": 2, "mixed_regime": 1}

    state = replay.save()
    assert state == {
        "version": 2,
        "replay": {"saved": True},
        "accepted_samples": 4,
        "rejected_samples": 3,
        "rejection_reasons": {"cross_boundary": 2, "mixed_regime": 1},
    }

    restored_inner = FakeReplay([])
    restored = BoundaryAwareReplay(restored_inner)
    restored.load(state)

    assert restored.rejected_samples == 3
    assert restored.accepted_samples == 4
    assert restored.rejection_reasons == {
        "cross_boundary": 2, "mixed_regime": 1
    }
    assert restored_inner.loaded == ({"saved": True}, None, None)
    assert restored.stats() == {
        "size": 1,
        "accepted_samples": 4,
        "rejected_samples": 3,
        "rejected_cross_boundary": 2,
        "rejected_mixed_regime": 1,
    }
    assert json.loads(artifact_path.read_text()) == {
        "version": 2,
        "max_attempts": 32,
        "accepted_samples": 4,
        "rejected_samples": 3,
        "rejection_reasons": {"cross_boundary": 2, "mixed_regime": 1},
    }

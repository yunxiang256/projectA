import numpy as np
import pytest

from shift_dreamer.adapter_bank import (
    AdapterBank,
    AdapterBankConfig,
    compose_low_rank,
)


def config() -> AdapterBankConfig:
    return AdapterBankConfig(capacity=2, feature_dim=3, rank=2, top_k=2)


def test_zero_initialized_bank_has_no_output_impact() -> None:
    bank = AdapterBank(config())
    features = np.ones((2, 3), np.float32)
    weights = np.zeros((2, 2), np.float32)

    result = compose_low_rank(features, bank.down, bank.up, weights)

    np.testing.assert_allclose(result, features)
    assert bank.down.shape == (2, 3, 2)
    assert bank.up.shape == (2, 2, 3)
    assert not bank.active.any()


def test_allocate_reuse_and_merge_emit_structured_events() -> None:
    bank = AdapterBank(config())

    first = bank.acquire(step=0)
    second = bank.acquire(step=1)
    reused = bank.reuse(first["adapter_id"], step=2)
    merged = bank.acquire(step=3)

    assert first == {"event": "allocate", "adapter_id": 0, "reason": "free_slot"}
    assert second["adapter_id"] == 1
    assert reused == {"event": "reuse", "adapter_id": 0, "reason": "retrieved"}
    assert merged["event"] == "merge"
    assert {"target", "source", "reason"}.issubset(merged)
    assert merged["reason"] == "capacity_exhausted"
    assert bank.active.sum() == 1


def test_state_round_trip_preserves_slots_and_parameters() -> None:
    bank = AdapterBank(config())
    bank.acquire(step=0)
    bank.down[0, 0, 0] = 1.5
    bank.up[0, 0, 1] = -2.0

    restored = AdapterBank(config())
    restored.load_state_dict(bank.state_dict())

    np.testing.assert_array_equal(restored.down, bank.down)
    np.testing.assert_array_equal(restored.up, bank.up)
    np.testing.assert_array_equal(restored.active, bank.active)
    assert restored.state_dict() == bank.state_dict()


def test_config_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        AdapterBankConfig(capacity=2, feature_dim=3, rank=2, top_k=3)

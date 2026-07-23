import math

import pytest

from shift_dreamer.detector import DetectorConfig, MultiChannelCUSUM

CHANNELS = ("dynamics", "observation", "reward")


def residuals(value: float = 0.1, **updates: float) -> dict[str, float]:
    result = {channel: value for channel in CHANNELS}
    result.update(updates)
    return result


def trace(detector: MultiChannelCUSUM) -> list[object]:
    events = [detector.update(residuals(), step) for step in range(20)]
    events.extend(
        detector.update(residuals(observation=0.1 + 0.02 * (step - 20)), step)
        for step in range(20, 180)
    )
    return events


def test_disabled_explicit_config_preserves_default_events_and_state() -> None:
    default = MultiChannelCUSUM(DetectorConfig())
    explicit = MultiChannelCUSUM(DetectorConfig(slow_enabled=False))

    for step in range(120):
        values = residuals(dynamics=0.2 + 0.01 * (step % 7))
        assert default.update(values, step) == explicit.update(values, step)

    assert explicit.state_dict() == default.state_dict()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("slow_window", 0),
        ("slow_threshold", 0.0),
        ("slow_threshold", math.inf),
        ("slow_drift", -0.1),
        ("slow_min_zscore", -0.1),
        ("slow_persistence", 0),
    ],
)
def test_slow_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        DetectorConfig(slow_enabled=True, **{field: value})


def test_slow_diagnostics_expose_causal_ewma() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=100.0,
        min_dwell=2,
        cooldown=20,
        slow_enabled=True,
        slow_window=3,
        slow_threshold=100.0,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(5):
        detector.update(residuals(), step)

    detector.update(residuals(), 5)
    detector.update(residuals(), 6)
    first = detector.update(residuals(observation=1.0), 7)
    second = detector.update(residuals(observation=1.0), 8)

    alpha = 2.0 / 4.0
    expected_first = alpha * first.diagnostics["observation/z"]
    expected_second = (
        alpha * second.diagnostics["observation/z"] + (1 - alpha) * expected_first
    )
    assert first.diagnostics["slow/observation/z"] == pytest.approx(expected_first)
    assert second.diagnostics["slow/observation/z"] == pytest.approx(expected_second)
    assert "slow/observation/cusum_pos" in first.diagnostics


def test_slow_mode_guards_fast_transient_during_post_warmup_dwell() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=100.0,
        persistence=1,
        min_dwell=3,
        cooldown=20,
        slow_enabled=True,
        slow_window=2,
        slow_threshold=1_000_000.0,
        slow_drift=0.0,
        slow_min_zscore=0.0,
        slow_persistence=1,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(5):
        detector.update(residuals(), step)

    guarded = detector.update(residuals(dynamics=10.0), 5)

    assert guarded.boundary is False


def test_post_warmup_transient_rebaselines_without_boundary() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=1_000_000.0,
        drift=0.5,
        min_dwell=3,
        cooldown=20,
        persistence=1,
        min_zscore=1.0,
        two_sided=True,
        slow_enabled=True,
        slow_window=2,
        slow_threshold=2.0,
        slow_drift=0.0,
        slow_min_zscore=1.0,
        slow_persistence=1,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(5):
        detector.update(residuals(dynamics=0.1 + 0.01 * (step % 2)), step)

    events = [
        detector.update(residuals(dynamics=0.2 + 0.01 * (step % 2)), step)
        for step in range(5, 9)
    ]

    assert all(event.boundary is False for event in events)


def test_slow_persistent_change_detects_after_guard_rebaseline() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=1_000_000.0,
        drift=0.0,
        min_dwell=3,
        cooldown=20,
        persistence=1,
        min_zscore=1.0,
        two_sided=True,
        slow_enabled=True,
        slow_window=2,
        slow_threshold=2.0,
        slow_drift=0.0,
        slow_min_zscore=1.0,
        slow_persistence=1,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(5):
        detector.update(residuals(dynamics=0.1 + 0.01 * (step % 2)), step)

    events = [
        detector.update(residuals(dynamics=0.2 + 0.01 * (step % 2)), step)
        for step in range(5, 8)
    ]
    events.extend(
        detector.update(residuals(dynamics=0.3), step) for step in range(8, 13)
    )

    boundaries = [event.step for event in events if event.boundary]
    assert len(boundaries) == 1
    assert 8 <= boundaries[0] <= 12


def test_slow_mode_freezes_reference_after_guard() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=100.0,
        min_dwell=2,
        cooldown=20,
        slow_enabled=True,
        slow_threshold=100.0,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(5):
        detector.update(residuals(dynamics=0.1 + 0.01 * (step % 2)), step)
    detector.update(residuals(), 5)
    detector.update(residuals(), 6)
    detector.update(residuals(), 7)
    before = detector.state_dict()["channels"]

    detector.update(residuals(), 8)
    after = detector.state_dict()["channels"]

    assert after == before


def test_slow_mode_does_not_alarm_on_one_fast_spike() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=2.0,
        drift=0.0,
        min_dwell=2,
        cooldown=20,
        persistence=1,
        min_zscore=1.0,
        two_sided=True,
        slow_enabled=True,
        slow_window=4,
        slow_threshold=1_000_000.0,
        slow_drift=0.0,
        slow_min_zscore=1.0,
        slow_persistence=1,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(5):
        detector.update(residuals(dynamics=0.1 + 0.01 * (step % 2)), step)
    detector.update(residuals(), 5)
    detector.update(residuals(), 6)
    detector.update(residuals(), 7)
    spike = detector.update(residuals(dynamics=10.0), 8)
    recovery = detector.update(residuals(), 9)

    assert spike.boundary is False
    assert recovery.boundary is False


def test_slow_positive_and_negative_accumulators_are_signed() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        threshold=100.0,
        drift=0.5,
        min_dwell=2,
        cooldown=20,
        slow_enabled=True,
        slow_window=2,
        slow_threshold=100.0,
        slow_drift=0.05,
        slow_min_zscore=0.1,
        slow_persistence=1,
        two_sided=True,
    )
    positive = MultiChannelCUSUM(config)
    negative = MultiChannelCUSUM(config)
    for step in range(5):
        positive.update(residuals(), step)
        negative.update(residuals(), step)
    pos_events = [
        positive.update(residuals(dynamics=0.1 + 0.03 * (step - 5)), step)
        for step in range(5, 100)
    ]
    neg_events = [
        negative.update(residuals(dynamics=0.1 - 0.03 * (step - 5)), step)
        for step in range(5, 100)
    ]

    assert max(event.diagnostics["slow/dynamics/cusum_pos"] for event in pos_events) > 0
    assert max(event.diagnostics["slow/dynamics/cusum_neg"] for event in neg_events) > 0
    assert all(
        event.diagnostics["slow/dynamics/cusum_neg"] == 0 for event in pos_events
    )
    assert all(
        event.diagnostics["slow/dynamics/cusum_pos"] == 0 for event in neg_events
    )


def test_fast_and_slow_paths_share_one_boundary() -> None:
    config = DetectorConfig(
        warmup_steps=10,
        threshold=2.0,
        drift=0.1,
        min_dwell=2,
        cooldown=30,
        persistence=1,
        two_sided=True,
        slow_enabled=True,
        slow_window=4,
        slow_threshold=2.0,
        slow_drift=0.05,
        slow_min_zscore=0.1,
        slow_persistence=1,
    )
    detector = MultiChannelCUSUM(config)
    events = [detector.update(residuals(), step) for step in range(10)]
    events.extend(detector.update(residuals(), step) for step in range(10, 12))
    events.extend(
        detector.update(residuals(dynamics=4.0), step) for step in range(12, 100)
    )

    boundaries = [event.step for event in events if event.boundary]
    assert len(boundaries) == 1
    assert boundaries[0] >= 10


def test_slow_state_round_trip_and_config_mismatch() -> None:
    config = DetectorConfig(
        warmup_steps=5,
        min_dwell=2,
        cooldown=10,
        slow_enabled=True,
        two_sided=True,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(40):
        detector.update(residuals(dynamics=0.1 + step * 0.01), step)

    restored = MultiChannelCUSUM(config)
    restored.load_state_dict(detector.state_dict())
    assert restored.state_dict() == detector.state_dict()

    mismatch = DetectorConfig(**{**config.__dict__, "slow_window": 64})
    with pytest.raises(ValueError, match="detector state config"):
        MultiChannelCUSUM(mismatch).load_state_dict(detector.state_dict())


def test_legacy_state_loads_with_slow_disabled() -> None:
    detector = MultiChannelCUSUM(DetectorConfig())
    state = detector.state_dict()
    restored = MultiChannelCUSUM(DetectorConfig(slow_enabled=False))
    restored.load_state_dict(state)
    assert restored.state_dict() == state

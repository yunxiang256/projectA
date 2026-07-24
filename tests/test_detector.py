import math

import pytest

from shift_dreamer.detector import DetectorConfig, MultiChannelCUSUM

CHANNELS = ("dynamics", "observation", "reward")


def residuals(value: float = 0.1, **updates: float) -> dict[str, float]:
    result = {channel: value for channel in CHANNELS}
    result.update(updates)
    return result


def test_stationary_residuals_do_not_alarm_after_warmup() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(
            warmup_steps=20,
            threshold=8.0,
            drift=0.5,
            min_dwell=5,
            cooldown=20,
            min_zscore=2.0,
            persistence=3,
        )
    )

    events = [
        detector.update(residuals(0.1), step)
        for step in range(200)
    ]

    assert not any(event.boundary for event in events)
    assert all(event.dominant_channel == "mixed" for event in events[-10:])


def test_abrupt_dynamics_shift_alarms_once_with_dominant_channel() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(
            warmup_steps=20,
            threshold=6.0,
            drift=0.5,
            min_dwell=5,
            cooldown=30,
        )
    )

    events = []
    for step in range(20):
        events.append(detector.update(residuals(), step))
    for step in range(20, 140):
        value = 5.0 if step >= 100 else 0.1
        events.append(detector.update(residuals(dynamics=value), step))

    boundaries = [event for event in events if event.boundary]
    assert len(boundaries) == 1
    assert 100 <= boundaries[0].step <= 105
    assert boundaries[0].dominant_channel == "dynamics"
    assert boundaries[0].change_probability > 0.5
    assert boundaries[0].diagnostics["dynamics/cusum"] >= 6.0


def test_gradual_shift_uses_hysteresis_and_cooldown() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(
            warmup_steps=20,
            threshold=5.0,
            drift=0.25,
            min_dwell=5,
            cooldown=40,
            hysteresis=0.5,
        )
    )

    events = []
    for step in range(20):
        events.append(detector.update(residuals(), step))
    for step in range(20, 180):
        value = 0.1 if step < 80 else min(4.0, 0.1 + (step - 80) * 0.08)
        events.append(detector.update(residuals(observation=value), step))

    boundaries = [event for event in events if event.boundary]
    assert len(boundaries) == 1
    assert boundaries[0].dominant_channel == "observation"
    assert all(
        event.step - boundaries[0].step >= 40
        for event in boundaries[1:]
    )


def test_detector_rejects_nonfinite_residuals() -> None:
    detector = MultiChannelCUSUM(DetectorConfig(warmup_steps=0))

    with pytest.raises(ValueError, match="residual must be finite"):
        detector.update(residuals(dynamics=math.nan), 0)


def test_detector_rejects_missing_or_extra_channels() -> None:
    detector = MultiChannelCUSUM(DetectorConfig(warmup_steps=0))

    with pytest.raises(ValueError, match="residual channels"):
        detector.update({"dynamics": 0.1, "observation": 0.1}, 0)
        with pytest.raises(ValueError, match="residual channels"):
            detector.update({**residuals(), "extra": 0.1}, 0)


def test_detector_ignores_slow_learning_drift_before_abrupt_shift() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(
            warmup_steps=20,
            threshold=8.0,
            drift=0.5,
            min_dwell=5,
            cooldown=20,
        )
    )
    events = []
    for step in range(5000):
        reward = 1.6 - 1.2 * step / 5000
        dynamics = 0.15 + 0.15 * abs(math.sin(step / 17))
        observation = 0.3 + 0.5 * abs(math.sin(step / 23))
        events.append(
            detector.update(
                residuals(dynamics=dynamics, observation=observation, reward=reward),
                step,
            )
        )
    for step in range(5000, 5100):
        events.append(detector.update(residuals(0.1, dynamics=5.0, reward=0.4), step))

    boundaries = [event.step for event in events if event.boundary]
    assert not [step for step in boundaries if step < 5000]
    assert 5000 <= boundaries[0] <= 5005


def test_detector_rebaselines_and_detects_second_persistent_shift() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(
            warmup_steps=10,
            threshold=5.0,
            drift=0.5,
            min_dwell=5,
            cooldown=10,
        )
    )
    boundaries = []
    for step in range(80):
        value = 0.1 if step < 20 else 5.0 if step < 60 else 9.0
        event = detector.update(residuals(dynamics=value), step)
        if event.boundary:
            boundaries.append((event.step, event.dominant_channel))

    assert boundaries == [(22, "dynamics"), (62, "dynamics")]


def test_change_probability_is_stable_for_large_threshold() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(warmup_steps=0, threshold=1000.0)
    )

    event = detector.update(residuals(0.0), 0)

    assert event.change_probability == 0.0


def test_detector_state_round_trip_preserves_future_events() -> None:
    config = DetectorConfig(
        warmup_steps=10,
        threshold=5.0,
        drift=0.5,
        min_dwell=5,
        cooldown=10,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(50):
        value = 0.1 if step < 20 else 5.0
        detector.update(residuals(dynamics=value), step)

    restored = MultiChannelCUSUM(config)
    restored.load_state_dict(detector.state_dict())

    assert restored.state_dict() == detector.state_dict()
    for step in range(50, 80):
        value = 5.0 if step < 60 else 9.0
        assert restored.update(residuals(dynamics=value), step) == detector.update(
            residuals(dynamics=value), step
        )


def test_detector_state_rejects_missing_channels() -> None:
    detector = MultiChannelCUSUM()
    state = detector.state_dict()
    channels = dict(state["channels"])
    channels.pop("reward")
    state["channels"] = channels

    with pytest.raises(ValueError, match="detector state channels"):
        detector.load_state_dict(state)


def test_two_sided_detector_detects_negative_shift() -> None:
    detector = MultiChannelCUSUM(
        DetectorConfig(
            warmup_steps=20,
            threshold=6.0,
            drift=0.5,
            min_dwell=5,
            cooldown=30,
            two_sided=True,
        )
    )

    events = [detector.update(residuals(), step) for step in range(20)]
    events.extend(
        detector.update(
            residuals(dynamics=-5.0 if step >= 100 else 0.1), step
        )
        for step in range(20, 140)
    )

    boundaries = [event for event in events if event.boundary]
    assert len(boundaries) == 1
    assert 100 <= boundaries[0].step <= 105
    assert boundaries[0].dominant_channel == "dynamics"
    assert boundaries[0].diagnostics["dynamics/z"] < -2.0
    assert boundaries[0].diagnostics["dynamics/cusum_neg"] >= 6.0


def test_two_sided_state_round_trip_preserves_future_events() -> None:
    config = DetectorConfig(
        warmup_steps=10,
        threshold=5.0,
        min_dwell=5,
        cooldown=10,
        two_sided=True,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(50):
        value = 0.1 if step < 20 else -5.0
        detector.update(residuals(dynamics=value), step)

    restored = MultiChannelCUSUM(config)
    restored.load_state_dict(detector.state_dict())
    assert restored.state_dict() == detector.state_dict()
    for step in range(50, 80):
        value = -5.0 if step < 60 else -9.0
        assert restored.update(residuals(dynamics=value), step) == detector.update(
            residuals(dynamics=value), step
        )


def test_two_sided_state_rejects_one_sided_configuration() -> None:
    state = MultiChannelCUSUM(DetectorConfig(two_sided=True)).state_dict()
    with pytest.raises(ValueError, match="detector state config"):
        MultiChannelCUSUM(DetectorConfig(two_sided=False)).load_state_dict(state)

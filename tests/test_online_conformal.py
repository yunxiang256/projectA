from shift_dreamer.online_conformal import (
    OnlineConformalCUSUM,
    OnlineConformalCUSUMConfig,
)
from shift_dreamer.transition_probe import (
    KNNTransitionProbe,
    KNNTransitionProbeConfig,
    TransitionRecord,
)


def transition(
    step: int, state: float, next_state: float
) -> TransitionRecord:
    return TransitionRecord(
        step=step,
        state=(state,),
        action=(0.0,),
        next_state=(next_state,),
    )


def fitted_probe() -> KNNTransitionProbe:
    train = tuple(
        transition(i, float(i % 4), float(i % 4) + 1.0)
        for i in range(20)
    )
    probe = KNNTransitionProbe(
        KNNTransitionProbeConfig(k=3, target="delta")
    )
    probe.fit(train)
    return probe


def test_conformal_pvalue_is_conservative() -> None:
    detector = OnlineConformalCUSUM(
        fitted_probe(),
        (
            transition(i, float(i % 4), float(i % 4) + 1.0)
            for i in range(20, 30)
        ),
    )

    assert detector.conformal_pvalue(-1.0) == 1.0
    assert detector.conformal_pvalue(float("inf")) == 1.0 / 11.0


def test_normal_transition_updates_reference() -> None:
    detector = OnlineConformalCUSUM(
        fitted_probe(),
        (
            transition(i, float(i % 4), float(i % 4) + 1.0)
            for i in range(20, 30)
        ),
        OnlineConformalCUSUMConfig(reference_capacity=32),
    )
    before = detector.reference_size

    event = detector.update(transition(31, 2.0, 3.0))

    assert event.boundary is False
    assert event.reference_updated is True
    assert detector.reference_size == before + 1


def test_shift_transition_triggers_and_freezes_reference() -> None:
    detector = OnlineConformalCUSUM(
        fitted_probe(),
        (
            transition(i, float(i % 4), float(i % 4) + 1.0)
            for i in range(20, 30)
        ),
        OnlineConformalCUSUMConfig(
            drift=0.1,
            threshold=1.0,
            persistence=1,
            reference_update_pvalue=0.2,
            reference_capacity=32,
        ),
    )
    before = detector.reference_size

    event = detector.update(transition(31, 2.0, 20.0))

    assert event.boundary is True
    assert event.pvalue < 0.2
    assert event.reference_updated is False
    assert detector.reference_size == before

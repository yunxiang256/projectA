import numpy as np

from shift_dreamer.router import RouterConfig, SparseLikelihoodRouter


def config() -> RouterConfig:
    return RouterConfig(capacity=2, top_k=2, context_dim=3, novelty_threshold=0.2)


def test_router_allocates_then_reuses_recurring_context() -> None:
    router = SparseLikelihoodRouter(config())
    context = np.array([1.0, 0.0, 0.0], np.float32)

    allocated = router.route(context, np.array([0.1, 0.0], np.float32), step=0)
    reused = router.route(context, np.array([0.9, 0.1], np.float32), step=1)

    assert allocated.adapter_ids == (0, -1)
    assert allocated.weights == (1.0, 0.0)
    assert allocated.event["event"] == "allocate"
    assert np.isfinite(allocated.confidence)
    assert reused.adapter_ids == (0, -1)
    assert reused.event["event"] == "reuse"


def test_router_uses_sparse_top_k_with_deterministic_ties() -> None:
    router = SparseLikelihoodRouter(
        RouterConfig(capacity=4, top_k=2, context_dim=3, novelty_threshold=-1.0)
    )
    for step in range(3):
        router.bank.acquire(step)

    decision = router.route(
        np.array([0.0, 1.0, 0.0], np.float32),
        np.array([0.8, 0.8, 0.2, -1.0], np.float32),
        step=4,
    )

    assert decision.adapter_ids == (0, 1)
    assert decision.weights[0] == decision.weights[1]
    assert sum(decision.weights) == 1.0


def test_router_emits_merge_when_capacity_is_exhausted() -> None:
    router = SparseLikelihoodRouter(config())
    router.route(np.array([1.0, 0.0, 0.0], np.float32), np.zeros(2), 0)
    router.route(np.array([0.0, 1.0, 0.0], np.float32), np.zeros(2), 1)

    decision = router.route(
        np.array([0.0, 0.0, 1.0], np.float32), np.zeros(2), 2
    )

    assert decision.event["event"] == "merge"
    assert {"target", "source", "reason"}.issubset(decision.event)


def test_router_state_round_trip() -> None:
    router = SparseLikelihoodRouter(config())
    router.route(np.array([1.0, 0.0, 0.0], np.float32), np.zeros(2), 0)
    state = router.state_dict()
    restored = SparseLikelihoodRouter(config())

    restored.load_state_dict(state)

    assert restored.state_dict() == state


def test_router_preserves_configured_adapter_rank() -> None:
    router = SparseLikelihoodRouter(
        RouterConfig(capacity=2, top_k=2, context_dim=3, rank=4)
    )

    assert router.bank.config.rank == 4


def test_router_novelty_uses_best_active_adapter_score() -> None:
    router = SparseLikelihoodRouter(
        RouterConfig(
            capacity=3,
            top_k=1,
            context_dim=3,
            novelty_threshold=0.5,
        )
    )
    router.bank.acquire(0)
    router.bank.acquire(1)

    decision = router.route(
        np.array([1.0, 0.0, 0.0], np.float32),
        np.array([0.1, 0.9, -1.0], np.float32),
        step=2,
    )

    assert decision.adapter_ids == (1,)
    assert decision.event["event"] == "reuse"

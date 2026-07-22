# Modular Adapter and Boundary Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fixed-capacity sparse low-rank adapter bank, likelihood router, and boundary-safe replay contract as the next validated SHIFT-Dreamer layer.

**Architecture:** Adapter parameters use static `[K, ...]` arrays with zero-impact initialization and sparse top-k composition. A host router maintains adapter occupancy/prototypes and emits explicit allocation/reuse/composition/merge events. A replay facade rejects sampled sequences that cross detected boundaries or regimes while delegating storage to the immutable upstream replay implementation.

**Tech Stack:** Python 3.11, NumPy, JAX, pytest 8.4.1, Ruff 0.12.5, Pyright 1.1.403.

## Global Constraints

- `/workspace/projectA` on `feature/shift-dreamer-server` is the source of truth.
- `third_party/dreamerv3_upstream` remains byte-for-byte unchanged and its manifest stays clean.
- Adapter capacity is static and defaults to `K=8`; top-k defaults to `2` and must satisfy `1 <= top_k <= K`.
- Every adapter is zero-initialized so allocation cannot change model output before learning.
- Oracle regime labels, schedule factors, scales, and boundaries never influence router selection or replay sampling.
- Capacity exhaustion emits a structured merge event; silent replacement is forbidden.
- Replay sequences contain one detected regime and never contain a detected boundary after index zero.
- No new dependencies are added; all state schemas are versioned and checkpointable.

## Files

- Create `src/shift_dreamer/adapter_bank.py` and `tests/test_adapter_bank.py`.
- Create `src/shift_dreamer/router.py` and `tests/test_router.py`.
- Create `src/shift_dreamer/boundary_replay.py` and `tests/test_boundary_replay.py`.
- Modify `src/shift_dreamer/benchmark/entrypoint.py` and `tests/benchmark/test_entrypoint.py` for opt-in replay wrapping.
- Create `tools/write_adapter_gate_report.py`, `tests/tools/test_write_adapter_gate_report.py`, and `docs/gates/gate-05-adapter-replay.md`.

---

### Task 1: Static Low-Rank Adapter Bank

- [ ] Write failing tests for zero-impact initialization, fixed `K=8` shape, sparse top-k composition, state round-trip, and explicit merge events.
- [ ] Run `pytest -q tests/test_adapter_bank.py`; expect missing-module failure.
- [ ] Implement `AdapterBankConfig`, `AdapterBankState`, `compose_low_rank(features, down, up, weights)`, and `AdapterBank.allocate/reuse/merge/state_dict/load_state_dict`. The merge event must contain `event`, `target`, `source`, and `reason`.
- [ ] Verify with `pytest`, Ruff, Pyright, compileall, and manifest verification.
- [ ] Commit `feat: add static sparse adapter bank`.

Required composition contract:

```python
def compose_low_rank(
    features: jax.Array,
    down: jax.Array,   # [K, feature_dim, rank]
    up: jax.Array,     # [K, rank, feature_dim]
    weights: jax.Array,  # [B, K], sparse and row-normalized
) -> jax.Array:
    residual = jnp.einsum("bi,kir,kro,bk->bo", features, down, up, weights)
    return features + residual
```

### Task 2: Likelihood Router and Capacity Events

- [ ] Write failing tests for deterministic prototype scoring, top-k sparsity, recurrence reuse, novel allocation, and capacity merge event emission.
- [ ] Run `pytest -q tests/test_router.py`; expect missing-module failure.
- [ ] Implement `SparseLikelihoodRouter` with `route(context, predictive_scores) -> RouteDecision`. Ties break by lower adapter id. `RouteDecision` contains fixed-length `adapter_ids`, `weights`, `event`, and `confidence`; no oracle fields are accepted in context.
- [ ] Implement checkpoint state and reject mismatched capacity/top-k configurations atomically.
- [ ] Verify focused tests, static checks, and manifest; commit `feat: add sparse likelihood router`.

### Task 3: Boundary-Safe Replay Facade

- [ ] Write failing tests with a fake replay that returns sequences containing boundary-at-zero, boundary-inside-window, mixed-regime, and valid stable sequences. Require rejection of invalid samples, bounded retry, and clear `ReplayBoundaryError` when no valid sample exists.
- [ ] Run `pytest -q tests/test_boundary_replay.py`; expect missing-module failure.
- [ ] Implement `BoundaryAwareReplay` with `add`, `sample`, `update`, `save`, and `load` delegation. `sample(batch)` retries at most `max_attempts=32`; validation accepts a boundary only at time index zero and requires all `detector/regime` values equal. It never reads oracle keys.
- [ ] Verify focused tests, static checks, and manifest; commit `feat: enforce boundary-safe replay sampling`.

### Task 4: Runtime Gate and Artifact Evidence

- [ ] Add opt-in entrypoint flags `--adapter-config` and `--boundary-replay`; baseline and detector launchers remain unchanged by default.
- [ ] Add tests proving the upstream replay factory is restored after construction errors and that detector-only runs do not enable adapters implicitly.
- [ ] Implement an artifact-only Gate 5 report that validates adapter state version/capacity, route event schema, merge events on exhaustion, replay rejection counters, and no oracle metadata.
- [ ] Run a 500-step GPU smoke using the detector launcher with adapter config `{capacity: 8, top_k: 2, rank: 8}` and boundary replay enabled.
- [ ] Run `pytest -q`, Ruff, Pyright, compileall, preflight, manifest verification, and `git diff --check`.
- [ ] Generate `docs/gates/gate-05-adapter-replay.md` only from artifacts and commit `test: verify adapter and boundary replay contracts`.

## Completion Criteria

- Adapter arrays retain static shapes and zero initialization is proven by test.
- Router decisions are sparse, deterministic, checkpointable, and oracle-free.
- Exhausted capacity produces an explicit merge event.
- Replay never returns a mixed-regime or cross-boundary training window.
- A real CUDA smoke produces adapter state, route events, replay counters, and a Gate 5 PASS.
- This gate validates contracts and plumbing; final recovery/forgetting claims still require long frozen-checkpoint experiments and ablations.

# Trainable Adapter RSSM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add gradient-trained, causally routed low-rank adapters to the DreamerV3 RSSM transition while preserving exact SHIFT-off parity.

**Architecture:** A NinJAX adapter module owns static `[K, D, R]` and `[K, R, D]` parameters. A SHIFT-side RSSM subclass applies the residual after upstream `_core()`, and a thin Agent subclass threads checkpointed dense routes through policy, replay training, and imagination.

**Tech Stack:** Python 3.11, JAX 0.4.33, NinJAX, DreamerV3 upstream snapshot, pytest, Ruff, Pyright.

## Global Constraints

- Work only in `/workspace/projectA` on `feature/shift-dreamer-server`.
- Never modify `third_party/dreamerv3_upstream`; its manifest must stay clean.
- Adapter capacity defaults to `K=8`, rank defaults to `8`, and all JAX shapes are static.
- `up` is exact zero at initialization; SHIFT-off output must be tensor-identical to upstream.
- Routes are dense, finite, non-negative, row-normalized `[... , K]` tensors and contain no oracle data.
- The route used at transition `t` is selected no later than `t-1`.
- No new dependency is permitted.

---

### Task 1: NinJAX Trainable Low-Rank Bank

**Files:**
- Create: `src/shift_dreamer/trainable_adapter.py`
- Create: `tests/test_trainable_adapter.py`

**Interfaces:**
- Produces: `TrainableAdapterConfig(capacity, feature_dim, rank)` and `TrainableLowRankBank(config, name)` with `__call__(features, route, enabled)`.

- [ ] Write tests that initialize the module with `nj.init`, assert `down`/`up` static shapes, exact identity for disabled and initial enabled calls, reject invalid route shape, and obtain a nonzero gradient for `up` through `jax.grad(nj.pure(...))`.
- [ ] Run `pytest -q tests/test_trainable_adapter.py`; expect missing-module failure.
- [ ] Implement parameters with `self.value`: random `down` scaled by `0.01`, zero `up`, and `jnp.einsum("...i,kir,kro,...k->...o", ...)`. Multiply the residual by a scalar boolean/float `enabled` gate.
- [ ] Run the focused tests, Ruff, Pyright, compileall, and upstream manifest verification.
- [ ] Commit `feat: add trainable low-rank adapter module`.

### Task 2: RSSM Transition Adapter and Tensor Parity

**Files:**
- Create: `src/shift_dreamer/trainable_rssm.py`
- Create: `tests/test_trainable_rssm.py`

**Interfaces:**
- Consumes: `TrainableLowRankBank`.
- Produces: `TrainableAdapterRSSM(upstream_rssm.RSSM)` with `_core(deter, stoch, action, route=None, enabled=False)`.

- [ ] Write a small-shape RSSM fixture using identical seeds and inputs for upstream and derived classes. Assert exact `_core()` parity when disabled and exact identity at initialization when enabled with a normalized route.
- [ ] Run the test and confirm RED because the derived class is absent.
- [ ] Implement `_core()` by calling `super()._core()` and applying `TrainableLowRankBank` to the returned deterministic tensor. Default route is a static all-zero `[B, K]` tensor.
- [ ] Add JIT and gradient tests proving output shape stability and nonzero `dyn/adapter/up` gradients.
- [ ] Run focused/static/manifest checks and commit `feat: adapt rssm transition with static routes`.

### Task 3: Causal Route State Through Observe and Imagination

**Files:**
- Modify: `src/shift_dreamer/trainable_rssm.py`
- Modify: `tests/test_trainable_rssm.py`

**Interfaces:**
- Produces: `initial()` carry field `adapter_route`; `observe(..., route=None)` accepts `[B,K]` or `[B,T,K]`; `imagine()` keeps the start route across the horizon; `loss(..., route=None)` uses the same route as observe.

- [ ] Write failing tests for reset-to-zero, explicit route precedence, sequence alignment, and fixed-route imagination.
- [ ] Override only `initial`, `entry_space`, `observe`, `_observe`, `imagine`, and `loss`, keeping calculations byte-equivalent to upstream except the explicit `_core(..., route)` call and extra carry field.
- [ ] Verify missing/invalid/non-finite/non-normalized routes fail outside JIT with clear messages.
- [ ] Run focused/static/manifest checks and commit `feat: thread causal routes through rssm`.

### Task 4: Agent and Detecting Facade Integration

**Files:**
- Create: `src/shift_dreamer/trainable_agent.py`
- Modify: `src/shift_dreamer/detecting_agent.py`
- Modify: `src/shift_dreamer/online_residuals.py`
- Modify: `src/shift_dreamer/benchmark/entrypoint.py`
- Modify: corresponding tests.

**Interfaces:**
- Produces: `make_trainable_agent_class(base_agent, upstream_rssm, adapter_config)`; dense replay field `adapter/route` with shape `[K]`; checkpointed `current_route[B,K]`.

- [ ] Write failing tests proving current route is injected before inner policy, new router decisions apply only to the next call, reset uses zero route, and checkpoint resume preserves the next route.
- [ ] Implement sparse-to-dense conversion with static one-hot scatter and add `adapter/route` only for adapter-enabled runs.
- [ ] Build the derived Agent by replacing `self.dyn` with `TrainableAdapterRSSM`, updating `self.modules[0]` and `self.opt.modules`, and overriding policy/loss only to pass causal routes.
- [ ] Add tensor-level upstream parity tests with adapters disabled and replay alignment tests with adapters enabled.
- [ ] Run focused/static/manifest checks and commit `feat: train dreamer with causal adapter routes`.

### Task 5: Gate 6 Gradient and Parity Smoke

**Files:**
- Create: `tools/write_trainable_adapter_gate_report.py`
- Create: `tests/tools/test_write_trainable_adapter_gate_report.py`
- Create: `docs/gates/gate-06-trainable-adapter.md`
- Modify: `tools/run_detector_shift.py` and launcher tests.

**Interfaces:**
- Produces artifact evidence for SHIFT-off parity, adapter gradient norm, parameter delta, finite loss, checkpoint restoration, and throughput.

- [ ] Add an artifact-only report fixture that rejects nonzero SHIFT-off differences, zero enabled adapter gradients, zero parameter delta, non-finite loss, missing checkpoint state, and oracle metadata.
- [ ] Extend the launcher with explicit `--trainable-adapters` and preserve all existing default commands.
- [ ] Run a 500-step parity smoke with SHIFT disabled and a 2000-step enabled smoke with a mass shift at step 1000.
- [ ] Generate Gate 6 only from artifacts; run full pytest, Ruff, Pyright, compileall, preflight, manifest verification, and `git diff --check`.
- [ ] Commit `test: verify trainable adapter gradients and parity`.

## Completion Criteria

- Adapter parameters are NinJAX model state and change under enabled training.
- SHIFT-off tensors match upstream exactly for the declared parity fixture.
- Policy, replay training, and imagination use causally aligned route weights.
- Checkpoints restore model adapter parameters plus detector/router/current-route state.
- Gate 6 PASS is backed by real CUDA artifacts and makes no return-improvement claim.

# Trainable Adapter RSSM Design

**Date:** 2026-07-22

**Status:** Approved continuation of the SHIFT-Dreamer research design

## Objective

Move low-rank adapter tensors from the host-only router bank into the NinJAX
model tree so they receive gradients, checkpoints, and optimizer updates while
keeping `third_party/dreamerv3_upstream` byte-for-byte unchanged. With SHIFT
disabled, the derived model must be tensor-identical to upstream DreamerV3.

## Chosen Architecture

Create a SHIFT-side `TrainableLowRankBank` and `TrainableAdapterRSSM`. The RSSM
subclass calls the upstream `_core()` first and then adds a route-weighted
low-rank residual to the deterministic state. The adapter uses static tensors
`down[K, deter, rank]` and `up[K, rank, deter]`; `down` is small random noise and
`up` is exact zero, so initial and disabled outputs are exact identity while
`up` receives a gradient on the first enabled update.

A SHIFT-side Agent subclass replaces only `self.dyn` after upstream
construction and updates the existing optimizer module tuple. Upstream policy,
training, report, encoder, decoder, reward, continuation, actor, and value code
remain inherited. RSSM methods that need route data are overridden in the SHIFT
namespace; the upstream snapshot is never patched on disk.

## Causal Route Contract

The route used for environment transition `t` must be selected no later than
`t-1`. `DetectingAgent` therefore maintains a checkpointed dense
`current_route[B, K]`. Before calling the JAX policy it injects that route under
`shift/adapter_route`; after observing the new residuals it computes and stores
the route for the next policy call. Replay records the route actually used, not
the newly proposed route. Router decision events remain in the separate
adapter event log.

Training reconstructs dense route weights with static shape `[B, T, K]`. RSSM
`observe()` consumes the recorded route per transition. RSSM `imagine()` keeps
the route from each start state fixed across the imagined horizon until the
uncertainty controller is implemented. This avoids using future residuals and
prevents oracle or non-causal information leakage.

## State and Optimization

Trainable adapter arrays live under `dyn/adapter/*` and are automatically saved
by the upstream agent checkpoint. Host router prototypes, the causal
`current_route`, and detector state remain in the `DetectingAgent` checkpoint.
Capacity, rank, feature dimension, and route width are static and validated on
load.

The first integration gate optimizes all existing DreamerV3 modules plus the
adapter. A later ablation may freeze the shared backbone with an optimizer
mask, but freezing is not required for the first correctness gate. Gradient
metrics must separately report adapter and shared-model norms.

## Alternatives Rejected

1. Adapting only `repfeat` after RSSM loss is simpler but does not adapt the
   transition or imagination dynamics.
2. Copying full upstream `agent.py` and `rssm.py` gives control but creates a
   large parity and maintenance burden.
3. Keeping NumPy adapter arrays in the host router cannot provide model
   gradients or optimizer state.

## Failure Rules

- Non-finite or non-normalized routes fail before JIT execution.
- Adapter capacity/rank mismatch fails checkpoint loading atomically.
- Missing route fields in an adapter-enabled replay batch fail explicitly.
- SHIFT-off mode never creates adapter replay fields or changes upstream output
  surfaces.
- Oracle schedule, factor, scale, regime ID, or change time never enters route
  tensors or model inputs.

## Test Gates

1. Exact identity output with disabled adapters and with zero-initialized `up`.
2. Static JIT shapes for multiple batch/time sizes at fixed `K` and rank.
3. Nonzero adapter gradient when enabled; no adapter effect when disabled.
4. Upstream-versus-derived RSSM tensor parity with the same seed and inputs.
5. Causal route alignment across reset, checkpoint resume, replay, and
   imagination.
6. GPU smoke proving adapter parameters change after a train step while the
   immutable upstream manifest stays clean.

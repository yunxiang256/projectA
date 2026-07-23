# Shadow-Reference Detector Design

## Status

Approved for implementation after the Gate 4A root-cause review on 2026-07-23.

## Problem and goal

The current online detector consumes posterior-conditioned residuals from the same world model that is being trained. On the abrupt mass shift, online adaptation reduces the dynamics signal to about 0.0025 mean change and reward error moves in the negative direction. Threshold/persistence sweeps cannot obtain low false alarms, low delay, and AUROC >= 0.85 on an independent seed. The goal is an oracle-free detector with a stable reference and transition predictions made before consuming the current observation. It must detect both positive and negative residual changes.

This design does not alter the upstream snapshot, shift labels, schedule severity, or the production Gate 1 matrix. It does not claim success from a single trace.

## Architecture

`DetectingAgent` keeps the continuously trained control agent and adds a host-side shadow policy path. The shadow reuses the control agent's compiled JAX policy function with a separate copy of `policy_params` and a separate RSSM carry. No second optimizer or training graph is constructed. Only the control path chooses actions and receives training updates; the shadow action is discarded.

During stable operation, shadow parameters are hard-synchronised from control policy parameters every 1,000 environment transitions. When a pre-boundary score reaches the freeze threshold, synchronisation stops. The shadow remains frozen through the accepted boundary and post-boundary rebaseline dwell. The sync interval, freeze threshold, rebaseline dwell, and epsilon are explicit config fields and part of the canonical run digest. Both shadow params and carry are checkpointed.

## Residuals and contrast

At each non-reset transition, both paths predict the current transition from the previous RSSM carry and previous action:

- `prior/dynamics`: unclipped posterior-to-prior KL per RSSM stochastic factor after the recurrent deterministic transition;
- `prior/observation`: prior-feature decoder NLL per observation element;
- `prior/reward`: prior-feature reward-head NLL.

The host detector receives the signed stabilised contrast for each channel:

```text
contrast_c = log1p(shadow_c / epsilon) - log1p(control_c / epsilon)
```

Raw shadow/control values, contrasts, and reference age are logged. No schedule, factor, scale, regime, or boundary metadata enters observations, actions, replay, residuals, detector inputs, or losses.

## Two-sided CUSUM

`MultiChannelCUSUM` gains a versioned two-sided mode. Each channel keeps positive and negative Page-CUSUM accumulators. The event score is the largest magnitude across signs/channels and diagnostics preserve the signed dominant channel. Existing one-sided configs remain unchanged, preserving DreamerV3 parity when SHIFT is disabled.

Proposed starting config (subject to declared calibration grid):

```yaml
warmup_steps: 5000
threshold: 8.0
drift: 0.5
min_dwell: 1000
cooldown: 5000
two_sided: true
sync_interval: 1000
freeze_probability: 0.25
rebaseline_dwell: 1000
epsilon: 1.0e-6
```

## Checkpoint and validation

The wrapper adds `shadow_reference` beside `base_agent` and `shift_detector`, containing schema version, sync counter, frozen flag, reference age, shadow policy parameters/carry, and config digest. Old checkpoints start a fresh reference and log that fact; pretrained regex loads never import shadow state; malformed state is rejected before mutation. `shadow_reference.enabled=false` preserves current action/carry/output behavior.

Unit tests cover signed state round trips, prior-feature normalization, contrast calculation, sync/freeze/rebaseline, checkpoint round trips, reset handling, oracle-key rejection, and disabled-mode parity. Calibration uses seed 0 at step 25,000; holdouts use independent seeds/times at 10,000 steps. Gate 4A is ready only if every holdout has AUROC >= 0.85, <=1 false alarm per 10k pre-shift transitions, no missed shift, median delay <=500 transitions, and <=1 repeated post-shift alarm per shift. Otherwise the gate remains NOT READY and the measured failure is documented.

## Risks

The extra policy pass may increase inference time, so control/shadow FPS are measured. Private upstream hooks are isolated in one module and contract-tested. Periodic sync, freeze-on-suspicion, reference-age logging, and independent holdout prevent stale-reference behavior from being hidden.

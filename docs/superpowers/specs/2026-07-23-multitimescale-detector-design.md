# Multi-Timescale Signed CUSUM Detector Design

## Status

Approved for design review after the 2026-07-23 cross-task frozen-detector screening. The current detector passes abrupt mass-shift screening on Cartpole, Walker, and Cheetah, but fails gradual shifts on all three tasks (AUROC 0.5; onset-relative delay above 1,000 steps). No paper-scale matrix will be treated as detector validation until this boundary is addressed or explicitly accepted as a scoped limitation.

## Goal and non-goals

The goal is an oracle-free detector that retains the existing abrupt-shift behavior while adding evidence for low-amplitude, persistent gradual changes. The detector must remain compatible with old checkpoints, preserve disabled-mode and one-sided parity, and use only prior-predictive shadow/control residual contrasts.

This change will not add schedule labels, regime IDs, task-specific thresholds, or oracle features. It will not change the control policy, replay boundaries, shadow policy, or world-model losses.

## Proposed architecture

`MultiChannelCUSUM` keeps the existing fast signed Page-CUSUM as the primary path. A second slow path consumes the same signed z-score stream after a causal EWMA smoother. The slow path has independent positive and negative accumulators per residual channel:

```text
slow_z_t = alpha * z_t + (1 - alpha) * slow_z_(t-1)
slow_pos_t = max(0, slow_pos_(t-1) + max(0, slow_z_t) - slow_drift)
slow_neg_t = max(0, slow_neg_(t-1) + max(0, -slow_z_t) - slow_drift)
```

The event score is the maximum over fast and slow signed accumulators. Fast diagnostics remain byte-for-byte compatible when the slow path is disabled. The slow path is disabled by default in legacy configurations and enabled explicitly for gradual calibration.

The proposed explicit configuration fields are:

- `slow_enabled: bool = False`
- `slow_window: int = 32` (EWMA span; causal and integer)
- `slow_threshold: float = 8.0`
- `slow_drift: float = 0.1`
- `slow_min_zscore: float = 0.25`
- `slow_persistence: int = 3`

The canonical event diagnostics add `slow/<channel>/z`, `slow/<channel>/cusum_pos`, and `slow/<channel>/cusum_neg` only when `slow_enabled` is true. Existing diagnostics remain unchanged when it is false. The probability and dominant-channel calculation use the winning path, while the existing cooldown, rebaseline, and boundary state machine is shared so one physical shift cannot create independent fast/slow alarms.

## State and checkpoint compatibility

Detector state version increments only for the new slow-enabled schema. Legacy v2/v3 state loads remain accepted when `slow_enabled` is false. A slow-enabled state requires exact slow configuration fields and per-channel EWMA/slow accumulator fields. Loading a state with mismatched slow configuration fails before mutating detector state. Config digests include all slow fields.

## Calibration protocol

Calibration and validation remain disjoint JSONL event logs. The calibration grid searches fast-only and slow-enabled candidates on:

- Cartpole abrupt and gradual;
- Walker abrupt and gradual;
- Cheetah abrupt and gradual;
- independent seeds and shift times for validation.

Ranking is lexicographic: missing boundaries, pre-shift false alarms, repeated alarms, then delay; AUROC is reported and used as a declared acceptance threshold, not optimized after looking at validation. The frozen candidate is selected from calibration only and evaluated once on independent holdouts.

The hard Gate 4A criteria become: every abrupt and gradual holdout has AUROC >= 0.85, false alarms <= 1 per 10,000 pre-shift transitions, no missed shift, median delay <= 500 transitions from the declared shift onset, and at most one repeated post-shift alarm per shift. If gradual evidence remains below threshold, the detector is reported as a scoped abrupt detector and the paper matrix does not claim universal shift detection.

## Testing and evidence

Unit tests will cover causal EWMA updates, positive/negative slow accumulators, disabled-mode byte parity, fast-path regression on existing synthetic traces, state round trips, legacy state loading, config mismatch rejection, finite-value validation, and shared cooldown behavior. Replay evaluation tests will cover gradual synthetic traces and ensure calibration-only ranking is preserved.

A server pilot will replay the already completed six cross-task logs before any new long training. Only if the pilot meets the hard criteria will new gradual runs be launched. Every report will include config digests, event SHA256 values, calibration/holdout split identities, and the immutable upstream manifest result.

## Risks and mitigations

A slow path can increase false alarms under nonstationary learning drift. This is controlled by calibration-only ranking, explicit slow thresholds, the existing warmup/rebaseline state machine, and independent holdouts. A slow alarm may be delayed by construction; the 500-step median-delay gate prevents accepting a detector that merely reacts eventually. If the slow path does not pass, the documented negative result remains valuable and the scope is narrowed rather than hiding the failure.

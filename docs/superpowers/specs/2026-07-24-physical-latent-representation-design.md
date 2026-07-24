# Physical and Latent Shift Representation Design

## Objective

Improve shift identifiability before any SHIFT-Dreamer training is launched.
The current kNN delta probe and online conformal-CUSUM are retained as measured
baselines, but remain blocked by long-horizon stationary false alarms and weak
mass/actuator AUROC. The next work therefore has two explicit gates:

1. **Representation Gate:** compare physically derived transition targets from
   the public proprioception trajectory.
2. **Latent Gate:** only after the first gate is informative, evaluate a frozen
   Dreamer world-model action-conditioned latent transition.

Neither gate may consume schedule labels in the detector or start the
220--320-run paper matrix.

## Representation Gate

`physical_representation.py` will derive targets from the existing public
record contract (`state`, `action`, `next_state`). For the DMC convention where
state is position followed by velocity, supported channels are:

- `delta`: full next-state increment;
- `velocity_delta`: velocity increment, an acceleration proxy;
- `position_delta`: position increment;
- `second_difference`: change in velocity increment using a strictly adjacent
  previous record.

The evaluator fits a frozen action-conditioned probe on a stationary prefix,
calibrates on a disjoint stationary interval, and scores a held-out stream.
Labels and the shift step exist only in the evaluator. It reports per-channel
AUROC, pre-shift false alarms per 10,000 transitions, first detection delay,
and a gate decision. The gate requires AUROC >= 0.85, false alarms <= 1 per
10,000, delay <= 500, and all three stationary seed controls to satisfy the
false-alarm limit.

## Latent Gate

The latent detector will consume a versioned artifact emitted by a frozen
Dreamer world model. Each record contains only:

- encoder posterior feature at time `t`;
- action at `t`;
- action-conditioned prior feature predicted for `t+1`;
- observed posterior feature at `t+1`;
- optional decoder-free reward and continuation residuals.

The detector fits a small transition model on the stationary prefix and uses
the same calibration and independent stationary-control protocol as the
Representation Gate. No online world-model updates, shift-time warmup, oracle
regime, or schedule metadata are allowed. The artifact schema is separate from
the public trajectory schema so that latent implementation changes cannot alter
the benchmark contract.

## Failure and promotion policy

- A failed channel is still recorded with hashes and metrics; it is not silently
  removed.
- The Representation Gate must pass before latent detector integration is
  attempted on the paper matrix.
- The Latent Gate must pass before router, adapter, replay, or uncertainty
  ablations are expanded.
- When every SHIFT feature is disabled, the eventual agent must retain the
  existing DreamerV3 parity test.

## Testing

Unit tests cover target dimensions, adjacent-step validation, finite-value
validation, deterministic scoring, and metric aggregation. Artifact tests
verify that no forbidden schedule terms are accepted. Integration tests run
the evaluator on synthetic stationary and shifted streams and assert the
reported gate fields. Existing upstream preflight remains mandatory.

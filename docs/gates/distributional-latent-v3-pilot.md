# Distributional Latent V3 Pilot

Date: 2026-07-24

## Protocol

- Frozen checkpoint: diagnostic-stationary-pretrain Cartpole seed 2
- Eval-only runs: 300 steps, GPU 2
- Stationary calibration: first 100 train records and next 100 calibration records
- Held-out abrupt mass shift: step 100, scale 3.0
- No schedule fields or oracle labels were written to V3 artifacts

## Results

| Metric | Held-out mass shift | Independent stationary control |
|---|---:|---:|
| Aggregated AUROC | 0.7546 | n/a |
| Categorical JS AUROC | 0.9640 | n/a |
| Deterministic AUROC | 0.9198 | n/a |
| First detection delay | 3 steps | n/a |
| False alarms / 10k | 100.0 | 401.34 |
| Gate | FAIL | FAIL |

The distributional exporter fixes the prior/posterior information-loss defect:
the categorical and deterministic channels are individually shift-sensitive.
However, the frozen reference bank and short calibration split are not stable
under policy-induced state drift. The independent stationary false-alarm rate
violates the hard limit by more than two orders of magnitude.

## Decision

The V3 latent gate remains BLOCKED. This smoke is not a paper result and does
not justify Gate 1, router/adapter/replay/uncertainty ablations, or the
220--320-run matrix. The next experiment must address cross-seed calibration
and long-horizon drift, then repeat the same held-out shift and stationary
controls. The existing V1 and V3 artifacts remain retained for auditability.

# Multi-Timescale Detector Pilot

## Objective

Determine whether the slow signed-CUSUM path can meet the preregistered Gate
4A criteria on gradual DMC shifts before any paper-scale experiment matrix.
This pilot is a detector decision gate, not a final performance claim.

## Runs

- Tasks: `dmc_cartpole_swingup`, `dmc_walker_walk`, `dmc_cheetah_run`.
- Schedules: abrupt mass x1.5 at step 7,000; gradual mass x1.0 to x1.5 from
  step 6,000 to 8,000.
- Steps: 10,000 per run; one environment; fixed seeds 0 and 1 for calibration,
  2 and 3 for validation.
- Method: shadow detector with slow diagnostics enabled, so calibration logs
  contain the expanded event schema.
- Fixed generation config: fast warmup 5,000, threshold 8, drift 0.5,
  min-dwell 1,000, cooldown 5,000, hysteresis 0.5, min-z-score 1,
  persistence 1, two-sided; slow window 64, slow threshold 8, slow drift
  0.05, slow min-z-score 0.25, slow persistence 1.

## Calibration and Holdout

Calibration uses only seed 0/1 event logs. The grid varies slow window,
threshold, drift, minimum z-score, and persistence. Validation uses only seed
2/3 logs and receives configs ranked on calibration. Event paths are disjoint
between splits, and every event digest plus run identity is recorded.

## Decision Gate

Every abrupt and gradual validation case must satisfy AUROC >= 0.85, false
alarms <= 1 per 10,000 pre-shift transitions, no missed boundary, median delay
<= 500 steps from shift onset, and <= 1 repeated post-shift alarm per shift.
If any gradual validation case fails, the detector is scoped as abrupt-only and
the 220-320-run paper matrix remains blocked. If inputs are incomplete or
nonzero, the gate is `BLOCKED_INPUT` and no publication claim is made.

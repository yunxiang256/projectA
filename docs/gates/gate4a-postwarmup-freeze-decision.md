# Gate 4A Post-Warmup Freeze Decision

**Result: FAIL_ABRUPT / BLOCK PAPER-SCALE MATRIX.** This iteration added a
slow-mode post-warmup calibration window and froze the slow detector reference
after calibration. The change removes the warmup transient alarm without
changing the disabled-detector path.

## Implementation

- During `[warmup_steps, warmup_steps + min_dwell)`, fast and slow accumulators
  are cleared and residuals are collected for rebaselining.
- At the end of that window, the reference mean and scale are rebuilt from the
  collected residuals.
- With `slow_enabled=true`, the reference stays frozen while the detector is
  armed; fast CUSUM cannot independently emit a boundary, so slow evidence is
  the confirmation path.
- `slow_enabled=false` retains the prior fast-only behavior and state schema.

## Artifact Replay

The calibration and holdout logs were replayed without launching training:

`outputs/analysis/gate4a-frozen-slow-calibration.json`

The best calibration-ranked holdout configuration achieved:

- mean AUROC: `0.7409`
- mean detection delay on detected cases: `24.3` steps
- missing boundaries: `6 / 12`
- pre-shift false alarms: `6 / 12`
- post-extra alarms: `0`

All six gradual holdouts were detected 5-31 steps after the annotated onset,
with no pre-shift alarm. All six abrupt holdouts alarmed around steps
`6020-6031`, before the annotated step `7000`, and therefore missed the true
abrupt boundary.

## Decision

The detector transient problem is improved, but the current residual stream
does not separate the abrupt physical shift at step 7000 from a similar
model-residual drift beginning near step 6000. This is a benchmark/evidence
limitation, not a threshold-tuning success. Keep the paper-scale 220-320-run
matrix blocked and do not claim universal abrupt-plus-gradual robustness.

Next work must either (1) repair the benchmark/world-model residual protocol
so the annotated abrupt shift is identifiable from pre-shift observations, or
(2) add an independently validated change feature with the same hidden-label
and no-oracle constraints. Do not relax the hard gate.

## Verification

- `205 passed`
- Ruff: clean
- Pyright: 0 errors, 0 warnings, 0 informations
- `compileall`: clean
- `third_party/dreamerv3_upstream` unchanged

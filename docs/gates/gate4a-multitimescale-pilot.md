# Gate 4A Multi-Timescale Pilot Decision

**Result: FAIL_GRADUAL / BLOCK PAPER-SCALE MATRIX.** The independent pilot
completed 24 artifact-producing runs: 12 calibration cases (seeds 0/1) and 12
validation cases (seeds 2/3), across Cartpole, Walker, and Cheetah with abrupt
and gradual mass schedules. Every run exited with code 0, produced a
checkpoint, and emitted the expanded slow diagnostics schema.

## Protocol

- Abrupt shift: mass x1.5 at step 7,000.
- Gradual shift: mass x1.0 to x1.5 from step 6,000 to 8,000.
- Each run: 10,000 steps, one environment, shadow detector, fixed generation
  config, disjoint calibration/validation event logs.
- Calibration grid: 24 slow-enabled candidates; validation ranking source is
  calibration only.
- Hard gate: AUROC >= 0.85, false alarms <= 1/10k, no missed boundary, delay
  <= 500 steps from shift onset, and <= 1 repeated post-shift alarm.

## Evidence

The machine-generated calibration report is
`gate4a-multitimescale-pilot-calibration-v4.json`, based on
`gate4a-multitimescale-pilot-manifest-v2.json`.

The top frozen validation candidate was:

```json
{
  "warmup_steps": 5000,
  "threshold": 8.0,
  "drift": 0.5,
  "min_dwell": 1000,
  "cooldown": 5000,
  "hysteresis": 0.5,
  "min_zscore": 1.0,
  "persistence": 1,
  "two_sided": true,
  "slow_enabled": true,
  "slow_window": 128,
  "slow_threshold": 16.0,
  "slow_drift": 0.1,
  "slow_min_zscore": 0.5,
  "slow_persistence": 1
}
```

It produced one pre-shift alarm and no post-shift boundary in every validation
case. AUROC varied by task and schedule (0.500-0.967), but AUROC alone does
not satisfy the boundary, false-alarm, and delay requirements.

## Decision

The slow path is not yet a publishable universal DMC detector. The project is
scoped to abrupt-shift evidence until a new detector design addresses the
world-model baseline transient without sacrificing gradual onset sensitivity.
Do not launch the 220-320-run paper-scale matrix or claim gradual robustness.
The existing abrupt-only cross-task evidence remains valid and unchanged.

## Provenance

- Calibration and validation run artifacts remain under ignored
  `outputs/multitimescale-pilot-v1/`.
- All event SHA256 values and split identities are in the machine-generated
  calibration report.
- Upstream DreamerV3 provenance remains clean.

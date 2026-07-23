# Gate 4A Cross-Task Frozen Detector Screening v1

**Result: ABRUPT PASS / GRADUAL FAIL.** The calibration-selected detector was frozen before these runs. It generalizes to three abrupt mass shifts but does not meet the preregistered gradual-shift threshold on any of the three tasks.

## Protocol

- Tasks: Cartpole Swingup, Walker Walk, Cheetah Run.
- Schedules: abrupt mass x1.5 at step 7,000; gradual mass x1.0 to x1.5 from step 6,000 to 8,000.
- Seed: 3 for each task/schedule; 10,000 steps per run.
- Frozen detector: warmup 7,000; threshold 8; drift 0.5; min dwell 1,000; cooldown 5,000; min z-score 1; persistence 1; two-sided enabled.

## Evidence

| Task | Schedule | AUROC | False alarms / 10k | Delay from evaluation step | Missing | Extra | Decision |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| cartpole | abrupt | 1.000 | 0.000 | 68 | False | 0 | PASS |
| cartpole | gradual | 0.500 | 0.000 | 1078 | False | 0 | FAIL |
| walker | abrupt | 0.898 | 0.000 | 351 | False | 0 | PASS |
| walker | gradual | 0.500 | 0.000 | 1191 | False | 0 | FAIL |
| cheetah | abrupt | 1.000 | 0.000 | 120 | False | 0 | PASS |
| cheetah | gradual | 0.500 | 0.000 | 1117 | False | 0 | FAIL |

Abrupt runs meet the declared AUROC >= 0.85, false-alarm <= 1/10k, no-miss, delay <= 500, and repeated-alarm <= 1 criteria. Gradual runs have AUROC 0.5 and delays above 1,000 steps when evaluated from the gradual onset; they fail the same detector criterion.

## Interpretation

This is a real generalization boundary, not a reporting omission. The current shadow-reference/CUSUM configuration is suitable for abrupt-shift screening on these tasks, but gradual shifts need a separate accumulation or slope-aware detector path before claiming universal DMC robustness. Do not start the 220-320 paper matrix with gradual detection claims.

## Provenance

- Run identities, event SHA256 values, and frozen config are recorded in `gate4a-shadow-reference-v1-cross-task-manifest.json`.
- Generated event logs remain under ignored `outputs/shadow-detector-v1/cross-task/`.
- Upstream immutable manifest remains clean.

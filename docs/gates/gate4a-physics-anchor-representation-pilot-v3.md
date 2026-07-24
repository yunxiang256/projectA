# Gate 4A PhysicsAnchor Representation Pilot v3

Decision: **BLOCKED**

## Scope

- Task: `dmc_cartpole_swingup`
- Seeds: 0, 1, 2
- Pretraining: 5,000 steps per seed
- Evaluation: 1,000 steps per seed
- Shift: abrupt mass x3 at evaluation-local step 300
- GPU: physical GPU 2 (`CUDA_VISIBLE_DEVICES=2`)
- Output: `/workspace/projectA/outputs/physics-anchor-representation-pilot-v3-retry-20260724`
- Corrected report: `report.corrected.json`

The upstream DreamerV3 snapshot was not modified. Latent artifacts contain
only the distributional contract fields and optional `physics_error`; oracle
and schedule files were used only for post-hoc audit, never by the evaluator.

## Protocol correction

The artifact `step` is a global checkpoint counter, not the local step of the
evaluation schedule. Seed 0 artifacts start at step 4235, although the shift
is applied at local step 300. The evaluator now treats `shift_step` as the
zero-based evaluation transition index and retains artifact steps only when
reporting detected boundaries. The pre-correction `report.json` is retained
as an audit trail but is not a gate result.

## Results

| Seed | Shift AUROC | Physics AUROC | Shift FAR / 10k | Delay | Stationary FAR / 10k | Shift gate | Control gate |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 0.8977 | 0.9508 | 733.3 | 6 | 2432.4 | fail | fail |
| 1 | 0.7318 | 0.8738 | 233.3 | 54 | 400.4 | fail | fail |
| 2 | 0.7903 | 0.8936 | 1233.3 | 0 | 2602.6 | fail | fail |

Hard limits are AUROC >= 0.85, false alarms <= 1 per 10,000, delay <= 500,
and three independent stationary controls passing. The physics channel is
consistently informative, but calibration and aggregate scoring are unstable
under policy-induced drift. No seed satisfies the full shift gate and no
stationary control passes.

## Promotion decision

PhysicsAnchor is retained as a diagnostic channel, not promoted into
SHIFT-Dreamer. Gate 1 and the 220--320-run paper matrix remain blocked. The
next research branch must improve cross-seed calibration and drift robustness,
then repeat this same protocol before router, replay, adapter, or uncertainty
ablations are authorized.

# Shift-Sensitive latent pilot

Decision: **NOT_READY**

This is a bounded Cartpole smoke pilot. It validates the frozen-checkpoint
and artifact protocol but does not support a publication or Gate 1 claim.

## Protocol

- Task: dmc_cartpole_swingup
- Seed: 2
- Pretraining steps: 300
- Evaluation steps: 300
- Shift: abrupt mass, step 100, scale 1.5
- Configuration digest: 7358d73ff966
- Shift-sensitive config: {"delta_weight": 0.05, "enabled": true, "hidden_dim": 128, "rank": 0, "transition_weight": 0.1}
- Frozen checkpoint: /workspace/projectA/outputs/shift-sensitive-pilot-v1/pretrain/dreamerv3-online-detector__dmc_cartpole_swingup__s2__d64278a914c1/ckpt/20260724T063152F015497

## Artifact integrity

| Split | Exit | Records | Dimensions | Checkpoint |
|---|---:|---:|---|---|
| calibration | 0 | 299 | {'posterior': 16, 'action': 1, 'prior_next': 16, 'posterior_next': 16} | /workspace/projectA/outputs/shift-sensitive-pilot-v1/pretrain/dreamerv3-online-detector__dmc_cartpole_swingup__s2__d64278a914c1/ckpt/20260724T063152F015497 |
| control | 0 | 299 | {'posterior': 16, 'action': 1, 'prior_next': 16, 'posterior_next': 16} | /workspace/projectA/outputs/shift-sensitive-pilot-v1/pretrain/dreamerv3-online-detector__dmc_cartpole_swingup__s2__d64278a914c1/ckpt/20260724T063152F015497 |
| mass_shift | 0 | 299 | {'posterior': 16, 'action': 1, 'prior_next': 16, 'posterior_next': 16} | /workspace/projectA/outputs/shift-sensitive-pilot-v1/pretrain/dreamerv3-online-detector__dmc_cartpole_swingup__s2__d64278a914c1/ckpt/20260724T063152F015497 |

All three eval streams passed strict latent schema validation, monotonic
steps, finite values, SHA-256 capture, and upstream manifest verification.

## Latent evaluator

- Train stream: control (299 records)
- Calibration stream: calibration (299 records)
- Held-out mass-shift stream: mass_shift (299 records)
- Scalar residuals: ['reward_error']
- AUROC: 0.5502 (required >= 0.85)
- False alarms per 10,000: 0.0000 (required <= 1)
- First detection delay: None (required <= 500)
- Detected boundary: []

The held-out shift had no detected boundary and AUROC was below the
preregistered threshold. The branch remains Gate-blocked; threshold tuning
alone is not accepted as a promotion path.

## V2 staged smoke (2026-07-24)

The V2 runner used a separate identity at
`/workspace/projectA/outputs/shift-sensitive-pilot-v2-smoke` with a 1,000-step
stationary pretrain and 300-step calibration, control, and held-out mass-shift
eval streams. All four runs exited with code 0; the frozen checkpoint and all
four latent artifacts passed strict validation and upstream verification.

- Configuration digest: `0f72262e4230`
- Control: false alarms `0.0` per 10,000; gate `PASS`
- Held-out mass shift: AUROC `0.6318592965`; false alarms `0.0` per 10,000;
  first detection delay `None`; gate `NOT_READY`
- Overall V2 decision: **NOT_READY**

The 5,000-step full pilot was deliberately not launched because the staged
smoke failed the preregistered AUROC and boundary-detection criteria. This is
evidence for the representation iteration, not a publication or Gate 1 claim.

## Detector warmup correction (2026-07-24)

Root-cause analysis found that the default Page-CUSUM warmup (`5000`) exceeded
the staged evaluation horizon, so the detector could not arm. The staged pilot
now uses a declared `warmup_steps=100`, `min_dwell=50`, and `cooldown=100`
without changing global detector defaults. The corrected smoke used digest
`27c7fa30d4b1` and produced no pre-shift false alarm; the Page-CUSUM detected
the mass shift at step `226` (delay `126`).

The corrected latent evaluator remains below the representation gate:
AUROC `0.6263819095`, no latent boundary, overall **NOT_READY**. The detector
plumbing is therefore validated, but the representation is not yet publishable.

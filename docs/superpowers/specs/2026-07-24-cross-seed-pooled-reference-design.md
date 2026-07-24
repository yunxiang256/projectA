# Cross-Seed Pooled Frozen Reference Design

## Status

Approved bounded design for the next Gate 4A representation branch. This
branch does not authorize Gate 1 or the 220--320-run paper matrix.

## Objective

Test whether a frozen reference bank pooled from independent stationary seeds
can reduce policy-induced calibration drift without absorbing a held-out
physics shift. The branch changes evaluator calibration only; it does not
modify DreamerV3, the upstream snapshot, the environment schedule, or latent
artifact contents.

## Non-goals

- Do not modify `third_party/dreamerv3_upstream`.
- Do not consume oracle, schedule, regime, factor, or shift metadata during
  reference fitting or scoring.
- Do not update the reference bank during a held-out evaluation stream.
- Do not tune thresholds on held-out shift records.
- Do not launch Gate 1, router/replay/adapter/uncertainty ablations, or the
  220--320-run matrix.

## Protocol

Use the existing three-seed PhysicsAnchor artifacts from
`outputs/physics-anchor-representation-pilot-v3-retry-20260724`.
For each held-out seed s, construct:

- reference train bank: the 100 train records from the other two seeds;
- calibration bank: the 100 calibration records from the other two seeds;
- held-out stationary control: seed s stationary artifact;
- held-out shift stream: seed s abrupt mass-shift artifact.

The held-out seed's records are never included in its reference or calibration
bank. `shift_step` is the zero-based evaluation-local transition index; the
artifact's global checkpoint step is retained only for reporting boundaries.
All four streams are parsed by the strict distributional artifact loader.

## Reference and calibration

Reuse the distributional latent reference-bank target and channel definitions:
`deterministic`, `logit_reference`, `categorical_js`, and optional `physics`.
Feature and residual scales are computed only from pooled stationary train
records. For every channel, compute robust calibration center and scale from
the pooled calibration scores, then freeze the conformal quantile threshold.
The aggregate score is the maximum non-negative normalized channel score.
No online reference update is allowed in this branch.

The evaluator returns per-channel AUROC, aggregate AUROC, pre-shift false
alarms per 10,000, first detection delay, post-shift extra alarms, and a
per-seed gate decision. It also records the seed membership and SHA-256 hashes
of every input artifact so that train/calibration leakage is auditable.

## Data flow

```text
stationary seed 0/1/2 artifacts
          |
          +--> leave-one-seed-out pooled train/calibration bank
          |             |
          |             +--> frozen robust reference + quantile threshold
          |
          +--> held-out stationary control ----> false-alarm gate
          |
          +--> held-out shift stream ----------> AUROC/delay gate
```

The evaluator receives only artifact records. Oracle files may be inspected
by a separate audit script to verify the benchmark, but their fields must not
enter the evaluator call or output report.

## Acceptance gates

Promote the protocol only if all three held-out seeds satisfy:

1. aggregate AUROC >= 0.85;
2. pre-shift false alarms <= 1 per 10,000 transitions;
3. detection delay <= 500 transitions;
4. stationary-control false alarms <= 1 per 10,000 transitions;
5. no calibration/train artifact overlap;
6. deterministic rerun with identical report hashes.

A single seed failure blocks promotion. If pooled frozen calibration fails,
record the negative result and move to representation redesign; do not rescue
the result with threshold search or shift-time adaptation.

## Implementation boundary

Add a focused evaluator function and pilot runner under `tools/`, with unit
tests for leave-one-seed-out membership, leakage rejection, offset global step
handling, and deterministic metrics. Keep existing single-bank evaluator
behavior unchanged. The pilot runner must consume existing artifacts first;
new GPU training is not part of this branch.

## Risks and mitigations

- **Cross-seed leakage:** enforce disjoint seed IDs and artifact hashes before
  scoring; fail closed on duplicate paths or hashes.
- **Shift absorption:** freeze both bank and threshold for the entire held-out
  stream; reject online updates in configuration validation.
- **Scale domination:** report each channel independently and retain robust
  per-channel normalization rather than trusting aggregate AUROC alone.
- **Global/local step confusion:** use record order for labels and delay while
  retaining original artifact steps only as audit output.
- **False promotion from one seed:** require all three LOSO reports to pass.

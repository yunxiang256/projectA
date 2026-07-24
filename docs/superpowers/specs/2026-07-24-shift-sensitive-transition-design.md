# Shift-Sensitive Latent Transition Design

## Status

Approved design for a bounded pilot. This document defines the next
implementation branch; it does not authorize Gate 1 or the 220--320-run paper
matrix.

## Objective

Improve frozen DreamerV3 latent-transition identifiability under DMC physics
shifts while preserving the unchanged upstream snapshot and the existing
oracle-free benchmark contract.

The primary intervention is an optional action-conditioned latent transition
auxiliary objective. A physical prediction head is a secondary diagnostic
component, not the primary contribution.

## Non-goals

- Do not modify third_party/dreamerv3_upstream.
- Do not consume schedule, regime, factor, or shift labels in the model or
  detector.
- Do not change DMC shift schedules, public trajectory schemas, or checkpoint
  evaluation semantics.
- Do not launch Gate 1 or the 220--320-run matrix before the independent latent
  Gate passes.
- Do not tune thresholds against the held-out shift stream.

## Architecture

The new code lives under src/shift_dreamer/ and wraps the upstream Agent class
at the existing benchmark entrypoint boundary.

### Disabled path

With shift_sensitive.enabled=false, the wrapper must:

- expose the same policy and train interfaces as the upstream Agent;
- emit no shift-sensitive losses or latent auxiliary outputs;
- preserve existing residual-detector behavior;
- pass the existing upstream checkpoint load and parity tests.

The disabled path is the compatibility contract, not merely a configuration
convention.

### Enabled path

With shift_sensitive.enabled=true, the wrapper adds a train-only auxiliary
module. It receives the current posterior feature, previous action, and the
action-conditioned prior feature already produced by RSSM imagination.

The module has no access to oracle metadata. It is trained jointly with the
world model and is frozen during eval-only checkpoint runs.

## Auxiliary objective

For a transition at time t, let z_t_post be the posterior feature, a_t the
previous action, z_{t+1}_prior the action-conditioned prior feature, and
z_{t+1}_post the observed posterior feature.

The primary loss is:

  L_transition = Huber(g_theta(z_t_post, a_t), stopgrad(z_{t+1}_post))

The first pilot uses the deterministic RSSM feature (deter plus flattened
stochastic state) as the prediction target. The loss is normalized by feature
dimension and batch/sequence size.

A secondary deterministic-delta head predicts:

  Delta z_t = z_{t+1}_post - z_t_post

with:

  L_delta = Huber(h_theta(z_t_post, a_t), stopgrad(Delta z_t))

The total world-model objective is:

  L_total = L_dreamer + lambda_transition * L_transition
            + lambda_delta * L_delta

Default pilot weights are lambda_transition=0.1 and lambda_delta=0.05. These
are frozen before evaluation and recorded in the run identity. No threshold or
weight selection may use the held-out shift stream.

The physical auxiliary head, if implemented in the pilot, predicts public
position/velocity delta targets only from the trajectory interface. It is
disabled by default and is evaluated as a separate ablation.

## Artifact and detector contract

The existing latent artifact schema remains unchanged:

- posterior
- action
- prior_next
- posterior_next
- optional decoder-free scalar residuals

The exporter must not emit loss values that depend on oracle labels. The
evaluator continues to fit on stationary train data, calibrate on a disjoint
stationary interval, and score held-out stationary and shift streams.

The pilot report must include:

- run identity and configuration digest;
- checkpoint path and artifact hashes;
- auxiliary-loss configuration;
- train/calibration/evaluation counts;
- AUROC;
- pre-shift false alarms per 10,000;
- first detection delay;
- missing-boundary and post-extra-alarm counts;
- explicit Gate decision.

## Pilot protocol

The first implementation pilot is deliberately small:

- task: dmc_cartpole_swingup;
- seed: 2;
- one environment;
- stationary pretraining only;
- one short shift-sensitive training run;
- eval-only checkpoint export on stationary control and abrupt mass shift;
- shift step: 100 for the 300-step exporter smoke, then a longer fixed pilot
  using the same pre-registered split;
- no router, adapter, replay, uncertainty, or policy update at evaluation.

The same frozen checkpoint must be used for stationary calibration,
stationary-control, and held-out shift evaluation. Any failed run is retained
as evidence and is not silently retried with altered thresholds.

## Acceptance gates

The branch is promoted only if all of the following hold:

1. Disabled-mode parity tests pass.
2. Enabled-mode training and eval-only smoke tests pass.
3. Latent artifacts load with strict monotonic steps and no forbidden metadata.
4. At least one held-out factor reaches AUROC >= 0.85.
5. Pre-shift false alarms are <= 1 per 10,000 transitions.
6. Detection delay is <= 500 transitions.
7. An independent stationary control satisfies the false-alarm limit.
8. The result is reproducible from the recorded run identity and hashes.

If any criterion fails, the branch remains Gate-blocked. The next iteration must
address representation or training identifiability; detector threshold tuning
alone is not an acceptable promotion path.

## Risks and mitigations

- Auxiliary loss changes policy behavior: compare disabled and enabled
  stationary rollouts under the same seed and retain a parity report.
- Loss collapse or posterior leakage: log per-term finite checks and compare
  prior/posterior feature scales.
- Checkpoint incompatibility: keep the module namespace isolated and test
  loading disabled checkpoints before enabled runs.
- Overfitting to Cartpole mass: do not promote from one factor alone; after
  a positive pilot, repeat on gravity or friction before Gate 1.
- Compute expansion: do not increase to multi-task or multi-seed runs until
  the single-task pilot passes the objective and artifact checks.

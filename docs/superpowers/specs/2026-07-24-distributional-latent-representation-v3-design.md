# Distributional Latent Representation V3 Design

## Objective

Replace the current frozen-latent probe, which only sees one-hot stochastic
samples and has failed the latent Gate, with an oracle-free distributional
transition representation that preserves RSSM prediction uncertainty and the
existing train-only PhysicsAnchor signal.

The representation is a research prerequisite. Gate 1 and the 220--320-run
paper matrix remain blocked until the independent detector gate passes.

## Root Cause

The current exporter writes feature_tensor(prior_feat) and feature_tensor(feat).
Their deterministic RSSM portions are identical by construction, while their
stochastic portions are sampled one-hot vectors. The evaluator therefore
estimates a transition from sampling noise rather than from RSSM predictive
distributions. Existing scalar residuals do not repair this information loss.

## V3 Artifact Contract

Add a versioned distributional artifact without removing the V1 contract.
Every record contains schema_version, step, reset=false, the previous posterior
deterministic state, the action, next-step prior and posterior deterministic
states, flattened next-step prior and posterior RSSM logits, and optional
scalar physics, reward, and continuation errors.

Records are strictly monotonic, finite, dimensionally consistent, and contain
no schedule, oracle, regime, factor, label, or shift metadata. The writer
rejects forbidden metadata and never imports benchmark schedule modules.

## Representation and Score

The exporter obtains distribution parameters directly from the existing RSSM
feature mappings (deter and logit). It does not modify the upstream snapshot.
The evaluator builds a frozen stationary reference bank and computes separate
channels: robust-scaled deterministic transition residual, categorical
Jensen-Shannon divergence between prior and posterior logits, action-conditioned
prior residual against the reference bank, and optional PhysicsAnchor,
reward, and continuation residuals.

Channel scores are aggregated only after robust median/MAD scaling. A
Page-CUSUM detector uses thresholds calibrated on a disjoint stationary split.
No online reference update, shift-time warmup, oracle regime, or schedule label
is permitted.

## PhysicsAnchor Integration

The existing PhysicsAnchor remains train-only and preserves disabled-path
DreamerV3 parity. V3 adds a stop-gradient export of its position/velocity
prediction error when the module is enabled. The export path is optional, so
old checkpoints remain loadable and V1 artifacts remain valid. A separate
three-seed Cartpole representation pilot is required if the existing frozen
checkpoint exporter does not pass.

## Promotion Gate

The V3 latent gate requires abrupt held-out shift AUROC >= 0.85, pre-shift
false alarms <= 1 per 10,000 transitions, first detection delay <= 500 steps,
all three independent stationary controls to satisfy the false-alarm limit,
and zero forbidden metadata with valid SHA-256 artifact records.

Any failed channel is retained in the report. Router, adapter, replay,
uncertainty, Gate 1, and paper-matrix experiments remain blocked on failure.

## Testing

Unit tests cover the V2 schema, logit flattening, categorical divergence,
dimension checks, forbidden metadata, and deterministic scoring. Integration
tests use synthetic stationary and shifted streams and verify the full gate
decision. Existing parity, upstream preflight, Ruff, Pyright, and full pytest
remain mandatory.

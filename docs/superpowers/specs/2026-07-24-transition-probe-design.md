# Shift-Sensitive Transition Probe Design

## Problem

The frozen DreamerV3 posterior/prior decoder residuals remain near-random or decrease after deterministic DMC physics shifts. Gate 4A is blocked, so the next experiment must isolate whether an explicitly action-conditioned physical transition model can detect the shift before changing the full Dreamer architecture.

## Scope

This phase builds an oracle-free transition-probe artifact. It does not modify `third_party/dreamerv3_upstream`, does not use schedule labels during fitting, and does not alter Dreamer policy behavior. The probe consumes public proprioception (`position`, `velocity`) and action transitions logged by `ShiftedEnv`. It fits only stationary transitions, then emits a normalized innovation score for frozen evaluation.

## Data contract

Each transition record contains exactly `step`, `reset`, `state`, `action`, and `next_state`. `state` and `next_state` concatenate position and velocity in their public observation order. No factor, scale, regime, schedule name, or oracle field is written to the trajectory artifact. Reset calls are recorded separately and never form training transitions.

## Probe

`TransitionProbe` fits a ridge affine predictor `next_state = [state, action, 1] W` on stationary transitions. It estimates a per-dimension robust scale from absolute residual median with a positive floor. The online score is the mean squared normalized innovation. Fit and score are deterministic for a fixed ordered artifact and configuration.

## Evaluation

The evaluation tool uses the hidden shift step only to calculate AUROC, first detection delay, and false alarms; the probe itself receives no shift step or label. A stationary control must have zero pre/post boundaries and no score distribution jump. An abrupt held-out factor must achieve AUROC >= 0.85 before integration into the Dreamer detector.

## Integration boundary

If the independent probe passes, a later design will attach the transition head to RSSM features and preserve DreamerV3 parity when disabled. If it fails, Gate 4A remains blocked and no router/replay/adapter matrix is started.

## Tests

Unit tests cover schema validation, ridge fitting, deterministic scoring, zero-scale protection, reset exclusion, and AUROC evaluation without oracle fields in trajectory records.

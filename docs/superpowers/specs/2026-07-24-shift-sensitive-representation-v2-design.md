# Shift-Sensitive Representation V2 Design

## Goal

Improve the failed Shift-Sensitive latent detector pilot by making the world model representation sensitive to public physical dynamics and by training transition predictions over multiple horizons, while preserving DreamerV3 parity when the feature is disabled.

## Evidence Driving This Design

The 300-step Cartpole pilot completed its checkpoint and artifact protocol, but the independent latent evaluator measured AUROC 0.5502, no detected boundary, and zero pre-shift false alarms. This is a representation/training-identifiability failure, not an artifact-integrity or threshold-selection failure. The next iteration therefore changes the learned representation and target geometry before any larger experiment matrix.

## Scope and Constraints

- All authoritative changes remain under /workspace/projectA.
- third_party/dreamerv3_upstream remains immutable and manifest-verified.
- No schedule, factor, regime, oracle, label, or shift-step metadata enters model inputs, auxiliary targets, detector state, or threshold calibration.
- Public DMC proprioception (position, velocity) is permitted as a training target because it is part of the environment observation.
- ShiftSensitiveConfig.enabled=false preserves policy outputs, checkpoint loading, detector outputs, and latent artifact schema.
- Train-only auxiliary parameters are not updated during eval-only checkpoint runs.
- No Gate 1 or 220--320 experiment matrix starts until the independent latent gate passes.
- Held-out shift streams never select weights, normalization constants, or thresholds.

## Architecture

### Physical anchor head

The enabled agent wrapper adds a train-only PhysicsAnchor module. It receives the current RSSM posterior feature and aligned action and predicts the next public position and velocity vectors. Position and velocity are normalized independently using a stop-gradient robust scale computed from the current training batch, with a positive normalization_epsilon floor.

The head is used only from Agent.loss. It is not added to policy_keys, ext_space, replay fields, latent artifact fields, or detector outputs. Its parameters are included in the existing optimizer only when the feature is enabled.

### Multi-horizon latent transition

The existing one-step action-conditioned latent transition remains the h=1 objective. The enabled wrapper additionally unrolls the transition predictor for the configured horizons [1, 3], consuming the aligned action sequence recursively and comparing each predicted feature with the corresponding posterior feature. Samples whose horizon crosses an episode boundary are masked out.

The multi-horizon term is the mean of valid per-horizon Huber losses for horizons greater than one; h=1 remains the existing one-step term. The unroll uses predicted features after the first step, so h=3 cannot collapse to three independent one-step targets.

### Configuration

The JSON configuration accepts the existing five fields plus:

{
  "physics_weight": 0.2,
  "multi_step_weight": 0.1,
  "horizons": [1, 3],
  "normalization_epsilon": 0.001
}

Legacy five-field configurations are normalized with these defaults. Extended configurations require exactly the extended field set. horizons must be a strictly increasing sequence of positive integers containing 1; the implementation rejects empty, duplicate, non-integer, or non-finite values.

## Loss Contract

For an enabled batch:

L_total = L_dreamer
        + transition_weight * L_transition_1
        + delta_weight * L_delta_1
        + multi_step_weight * L_transition_multi
        + physics_weight * (L_position + L_velocity)

All target tensors and robust scales are wrapped in stop_gradient. Huber losses are reduced over valid samples and feature dimensions only. If no valid sample remains for a horizon, that horizon contributes exact zero and the metrics record its valid count.

The disabled path returns the upstream loss payload without allocating auxiliary modules or adding metric keys.

## Data Flow and Artifacts

Training reads only obs, prevact, and upstream repfeat. Public position/velocity targets are consumed inside the loss wrapper. Evaluation loads the frozen checkpoint through the existing benchmark bridge.

The latent JSONL artifact remains unchanged:

- step
- reset
- posterior
- action
- prior_next
- posterior_next
- optional reward_error and continuation_error

The physical anchor predictions and multi-horizon metrics never enter this artifact. Each pilot records normalized configuration, identity digest, checkpoint path, artifact hashes, counts, evaluator metrics, and an explicit PASS or NOT_READY decision.

## Failure Handling

- Invalid config, shape mismatch, boundary mask mismatch, non-finite input, and missing public targets fail closed before a training run is launched.
- Missing checkpoint, empty/malformed artifact, non-monotonic steps, dimension mismatch, or upstream manifest changes fail closed.
- A nonzero training/evaluation exit is retained as evidence and is not silently retried.
- AUROC or false-alarm failure produces NOT_READY; threshold tuning alone cannot promote the branch.

## Validation Sequence

1. Pure objective tests for multi-horizon unroll, robust normalization, masks, finite-value validation, and legacy config parsing.
2. Disabled parity tests for loss payload, policy outputs, checkpoint round trip, detector outputs, and latent artifact keys.
3. Enabled wrapper tests for physical target alignment, h=1/h=3 metrics, episode-boundary masking, and train-only parameter registration.
4. 1k-step Cartpole training smoke with a frozen eval-only checkpoint.
5. 5k-step Cartpole seed-2 pilot using independent stationary calibration/control and held-out abrupt mass shift.
6. Promote to gravity and friction only if all latent gate criteria pass.

The latent gate criteria remain AUROC >= 0.85, pre-shift false alarms <= 1 per 10,000 transitions, first detection delay <= 500 transitions, and an independent stationary control satisfying the false-alarm bound.

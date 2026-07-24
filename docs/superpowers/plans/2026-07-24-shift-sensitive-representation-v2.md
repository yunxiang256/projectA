# Shift-Sensitive Representation V2 Implementation Plan

> For agentic workers: REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

Goal: improve latent identifiability with public-proprioception anchoring, recursive multi-horizon prediction, and robust normalization while preserving disabled DreamerV3 parity.

Architecture: extend ShiftSensitiveConfig compatibly, keep pure tensor helpers in shift_sensitive_transition.py, add a train-only PhysicsAnchor and multi-horizon loss in shift_sensitive_agent.py, then parameterize the existing pilot runner for 1k-step smoke and 5k-step evidence.

Tech stack: Python 3.11, JAX, NinJax, NumPy, pytest, Ruff, Pyright, existing benchmark bridge.

## Global Constraints

- Never modify /workspace/projectA/third_party/dreamerv3_upstream.
- enabled=false preserves policy, checkpoint, detector, and latent artifact behavior.
- Only public position/velocity observations are auxiliary targets.
- No schedule, factor, regime, oracle, label, or shift-step metadata enters model inputs.
- Train-only auxiliary parameters are not updated by eval_only runs.
- Latent JSONL schema remains unchanged.
- Use /root/miniconda3/envs/shift-dreamer/bin/python on the server.
- Do not start Gate 1 or the 220--320 matrix before the latent gate passes.

---

### Task 1: V2 configuration and pure helpers

Files:
- Modify src/shift_dreamer/shift_sensitive_transition.py
- Modify src/shift_dreamer/benchmark/entrypoint.py
- Test tests/test_shift_sensitive_transition.py
- Test tests/benchmark/test_entrypoint.py

Interfaces:
- ShiftSensitiveConfig(..., physics_weight=0.2, multi_step_weight=0.1, horizons=(1, 3), normalization_epsilon=1e-3)
- robust_scale(values, epsilon)
- masked_huber_mean(prediction, target, mask, scale=None)
- unroll_transition(module, posterior, actions, horizons)
- physics_anchor_targets(obs)

Steps:
- [ ] Write failing tests for legacy config normalization, V2 validation, stop-gradient robust scale, masked Huber, recursive h=1/h=3 unroll, and public physics target validation.
- [ ] Run pytest tests/test_shift_sensitive_transition.py tests/benchmark/test_entrypoint.py -q and confirm missing-interface failures.
- [ ] Implement the helpers with finite positive MAD scales, exact zero for empty masks, recursive predicted-feature input, and JSON list serialization for horizons.
- [ ] Accept the legacy five-field schema and an exact extended schema; reject unknown fields and malformed horizons.
- [ ] Run the focused tests, Ruff check src tests tools, and Pyright -p .; require zero failures and zero errors.
- [ ] Commit with message feat: add multi-horizon shift-sensitive loss helpers.

### Task 2: Physics anchor and multi-horizon Agent loss

Files:
- Modify src/shift_dreamer/shift_sensitive_agent.py
- Modify src/shift_dreamer/shift_sensitive_transition.py
- Test tests/test_shift_sensitive_agent.py
- Test tests/test_detecting_agent.py

Interfaces:
- PhysicsAnchor(nj.Module)
- physics_anchor_loss(module, posterior, action, target, mask, epsilon)
- ShiftSensitiveAgent.loss retains the upstream tuple shape and adds shift_transition_multi, shift_physics, shift_physics_position, and shift_physics_velocity metrics.

Steps:
- [ ] Write failing tests for disabled byte parity, enabled module registration, aligned position/velocity targets, h=3 boundary masking, new metrics, and missing/non-finite target rejection.
- [ ] Run pytest tests/test_shift_sensitive_agent.py tests/test_detecting_agent.py -q and confirm failures.
- [ ] Implement PhysicsAnchor as a small NinJax MLP registered only when enabled; do not touch policy, policy_keys, ext_space, or artifact export.
- [ ] Extend loss to compute h=1 transition/delta, recursive extra horizons, boundary masks from obs[is_first], and robustly normalized position/velocity losses.
- [ ] Run focused tests plus all V2 transition tests, Ruff, and Pyright.
- [ ] Commit with message feat: train physics-anchored multi-horizon latent loss.

### Task 3: Staged pilot protocols and evidence

Files:
- Modify tools/run_shift_sensitive_pilot.py
- Modify docs/gates/shift-sensitive-latent-pilot.md
- Test tests/tools/test_run_shift_sensitive_pilot.py

Interfaces:
- run_shift_sensitive_pilot(..., pretrain_steps=5000, eval_steps=1000)
- run_shift_sensitive_smoke(..., pretrain_steps=1000, eval_steps=300)
- Existing validator and latent evaluator remain the only artifact evaluators.

Steps:
- [ ] Write failing tests for distinct smoke/full identities, recorded budgets and V2 digest, one frozen checkpoint, collision refusal, and NOT_READY reports.
- [ ] Run the pilot tests and confirm missing staged interfaces fail.
- [ ] Parameterize the runner; keep smoke at 1000/300 and full at 5000/1000; validate each artifact and evaluate disjoint control/calibration/mass-shift streams before writing the report.
- [ ] Run staged tests, Ruff, and Pyright.
- [ ] Run the 1k smoke with output root outputs/shift-sensitive-pilot-v2-smoke; retain evidence even when NOT_READY.
- [ ] Run the 5k pilot only if the smoke passes; record hashes, counts, AUROC, false alarms, delay, and explicit decision.
- [ ] Commit with message feat: add staged shift-sensitive representation pilots.

## Verification Checklist

- pytest -q has zero failures.
- Ruff is clean.
- Pyright has zero errors and warnings.
- Upstream git status is empty.
- Disabled parity passes before any Gate decision.
- V2 report is PASS only if every preregistered latent criterion passes; otherwise it remains NOT_READY.

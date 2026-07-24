# Shift-Sensitive Transition Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an independent, oracle-free action-conditioned proprioception transition probe and benchmark it before any Dreamer detector integration.

**Architecture:** `ShiftedEnv` writes a public trajectory artifact containing only state/action transitions. `transition_probe.py` validates artifacts, fits a deterministic ridge affine model on stationary data, and scores normalized innovations. `evaluate_transition_probe.py` computes gate metrics using labels supplied only by the evaluator.

**Tech Stack:** Python 3.11, NumPy, existing `ShiftedEnv`, pytest, Ruff.

## Global Constraints

- Never modify `third_party/dreamerv3_upstream`.
- Probe fitting must not consume oracle schedule metadata or shift labels.
- Keep trajectory and oracle artifacts separate.
- Do not launch the 220--320-run matrix before the independent probe gate passes.

---

### Task 1: Define and validate the transition artifact

**Files:**
- Modify: `src/shift_dreamer/benchmark/env.py`
- Modify: `src/shift_dreamer/benchmark/entrypoint.py`
- Test: `tests/benchmark/test_env.py`

**Interfaces:**
- `ShiftedEnv(env, schedule, oracle_path, trajectory_path=None)` writes transition records when `trajectory_path` is provided.
- `patch_upstream_make_env` passes `run_dir / "trajectory" / ...jsonl`.

- [ ] Write failing tests for reset exclusion and exact public trajectory keys.
- [ ] Run `pytest tests/benchmark/test_env.py -k trajectory` and confirm failure.
- [ ] Add optional trajectory writer; retain existing oracle behavior and do not write schedule metadata to trajectory records.
- [ ] Run targeted tests and Ruff.
- [ ] Commit `feat: record oracle-free proprio transitions`.

### Task 2: Implement deterministic TransitionProbe

**Files:**
- Create: `src/shift_dreamer/transition_probe.py`
- Test: `tests/test_transition_probe.py`

**Interfaces:**
- `TransitionProbeConfig(ridge=1e-3, scale_floor=1e-4)`
- `TransitionProbe.fit(records) -> None`
- `TransitionProbe.score(record) -> float`
- `load_transition_records(path) -> tuple[TransitionRecord, ...]`

- [ ] Write failing tests for exact schema, deterministic ridge coefficients, finite score, and zero-scale floor.
- [ ] Run targeted tests and confirm failure.
- [ ] Implement NumPy-only ridge solve and robust residual scale.
- [ ] Run targeted tests and Ruff.
- [ ] Commit `feat: add deterministic transition probe`.

### Task 3: Add offline gate evaluator

**Files:**
- Create: `tools/evaluate_transition_probe.py`
- Test: `tests/tools/test_evaluate_transition_probe.py`

**Interfaces:**
- `evaluate_probe(train_path, eval_path, shift_step, config) -> dict[str, object]`
- Output includes `auroc`, `false_alarm_rate_per_10k`, `first_detection_delay`, `missing_boundary`, and `passes_hard_gate`.

- [ ] Write failing synthetic stationary/shifted tests.
- [ ] Run targeted tests and confirm failure.
- [ ] Implement evaluation with labels local to the evaluator and no oracle data in records.
- [ ] Run targeted tests and Ruff.
- [ ] Commit `feat: add transition probe gate evaluator`.

### Task 4: Collect and audit a short server artifact

**Files:**
- Modify: `docs/gates/gate4a-checkpointed-protocol-decision.md`

- [ ] Run one stationary control and one held-out abrupt factor with the frozen checkpoint, 3,000 steps each.
- [ ] Fit on stationary trajectory only and evaluate both artifacts.
- [ ] Record hashes, AUROC, false alarms, delay, and decision.
- [ ] Run full pytest, Ruff, compileall, and upstream manifest verification.
- [ ] Commit `docs: record transition probe gate result`.



### Task 5: Extend the probe with non-parametric delta dynamics

**Files:**
- Modify: src/shift_dreamer/transition_probe.py
- Modify: tools/evaluate_transition_probe.py
- Test: tests/test_transition_probe.py
- Test: tests/tools/test_evaluate_transition_probe.py

- [x] Add deterministic kNN transition residual scoring with strict schema checks.
- [x] Add delta = next_state - state target mode without changing affine/default behavior.
- [x] Add independent calibration artifact and conservative conformal threshold.
- [x] Validate on mass, gravity, actuator-gain, and friction artifacts.
- [x] Run full pytest, Ruff, compileall, and upstream preflight.
- [ ] Resolve long-horizon cross-seed false alarms before Dreamer integration.



### Task 6: Online reference-set conformal CUSUM

**Files:**
- Create: src/shift_dreamer/online_conformal.py
- Create: tools/evaluate_online_transition_probe.py
- Test: tests/test_online_conformal.py
- Test: tests/tools/test_evaluate_online_transition_probe.py

- [ ] Write failing tests for conservative p-values, reference-freeze behavior, and boundary emission.
- [ ] Implement bounded reference updates and Page-CUSUM state transitions.
- [ ] Implement streaming evaluator with hidden labels only in the evaluator.
- [ ] Validate on four shifts and three stationary seeds.
- [ ] Keep Dreamer integration blocked until all hard-gate metrics pass.



### Task 6 result

- [x] Online conformal p-values and Page-CUSUM state transitions implemented.
- [x] Bounded reference updates freeze while suspicious evidence accumulates.
- [x] Streaming evaluator corrected to start after calibration.
- [x] Targeted tests and real artifact evaluation completed.
- [x] Pyright restored in the shift-dreamer environment with the domestic
      PyPI mirror and nodejs-wheel-binaries.
- [ ] Hard gate remains blocked: stationary false alarms and mass/actuator
      AUROC do not satisfy the thresholds.

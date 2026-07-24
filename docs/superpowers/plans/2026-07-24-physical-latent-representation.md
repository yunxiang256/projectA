# Physical and Latent Shift Representation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Add an independently testable physical-representation Gate and define the frozen latent-transition artifact needed for the next detector branch.

**Architecture:** Keep `transition_probe.py` and the online CUSUM baseline unchanged. Add a focused physical target/evaluation module that reuses `TransitionRecord`, then add a schema-only latent artifact module; integration with Dreamer is a separate task gated on measured physical results.

**Tech Stack:** Python 3.11, NumPy, dataclasses, pytest, Ruff, Pyright.

## Global Constraints

- Never modify `third_party/dreamerv3_upstream`.
- Detector code must not read oracle schedule metadata or shift labels.
- Preserve the exact public transition record schema.
- Do not launch Gate 1 or the 220--320-run matrix before both detector gates pass.
- Use the `shift-dreamer` conda environment for server validation.

---

### Task 1: Physical representation targets

**Files:**
- Create: `src/shift_dreamer/physical_representation.py`
- Test: `tests/test_physical_representation.py`

**Interfaces:**
- `RepresentationMode = Literal["delta", "velocity_delta", "position_delta", "second_difference"]`
- `derive_target(record, mode, previous=None) -> tuple[float, ...]`
- `validate_adjacent(previous, current) -> None`

- [ ] Write failing tests for each mode, odd state dimensions, non-adjacent second differences, and non-finite values.
- [ ] Run `pytest tests/test_physical_representation.py -q` and confirm collection or assertion failures.
- [ ] Implement strict mode validation; treat the state midpoint as the position/velocity split and reject odd dimensions for velocity-derived modes.
- [ ] Run the targeted tests, Ruff, and Pyright.
- [ ] Commit `feat: add physical transition representations`.

### Task 2: Representation evaluator

**Files:**
- Create: `tools/evaluate_physical_representation.py`
- Test: `tests/tools/test_evaluate_physical_representation.py`

**Interfaces:**
- `PhysicalRepresentationEvalConfig`
- `evaluate_representations(train_path, calibration_path, eval_path, shift_step, modes, config) -> dict[str, object]`

- [ ] Write synthetic tests for stationary false alarms, shifted AUROC, delay, and per-mode output.
- [ ] Run the tests and confirm failure before implementation.
- [ ] Reuse `KNNTransitionProbe` only for fitting/scoring mechanics and apply `derive_target` for mode-specific residuals; keep labels local to the evaluator.
- [ ] Implement deterministic JSON output with artifact SHA-256 hashes and `passes_representation_gate`.
- [ ] Run targeted tests, Ruff, compileall, and Pyright.
- [ ] Commit `feat: add physical representation gate evaluator`.

### Task 3: Run physical Gate and record evidence

**Files:**
- Create: `tools/run_physical_representation_matrix.py`
- Modify: `docs/gates/gate4a-checkpointed-protocol-decision.md`

- [ ] Run all four existing shift artifacts and three stationary seed artifacts with frozen configuration.
- [ ] Record per-mode metrics, hashes, and the pass/fail decision without changing the detector baseline.
- [ ] Run full pytest, Ruff, compileall, Pyright, and upstream preflight.
- [ ] Commit `docs: record physical representation gate`.

### Task 4: Latent artifact contract

**Files:**
- Create: `src/shift_dreamer/latent_transition.py`
- Test: `tests/test_latent_transition.py`

- [ ] Write failing tests for exact keys, dimensional consistency, monotonic steps, and forbidden oracle terms.
- [ ] Implement loader and deterministic residual target extraction without importing Dreamer internals.
- [ ] Run targeted tests and static checks.
- [ ] Commit `feat: define frozen latent transition artifact`.

### Task 5: Frozen latent probe pilot

**Files:**
- Create: `tools/evaluate_latent_transition.py`
- Modify: `docs/superpowers/specs/2026-07-24-physical-latent-representation-design.md`

- [ ] Add a pilot evaluator with the same calibration, stationary-control, AUROC, false-alarm, and delay fields.
- [ ] Connect it only to a manually exported frozen artifact; do not modify Dreamer training or launch Gate 1.
- [ ] If the latent Gate passes, write a separate SHIFT-Dreamer integration plan; otherwise record the blocker and keep all large-scale training blocked.


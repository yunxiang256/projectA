# Multi-Timescale Signed CUSUM Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Extend SHIFT-Dreamer’s oracle-free detector with a causal multi-timescale signed CUSUM path that improves gradual-shift detection without regressing abrupt behavior, checkpoint compatibility, or DreamerV3 parity.

**Architecture:** Keep the existing fast signed Page-CUSUM as the default path. Add an opt-in slow path that applies a causal EWMA to signed z-scores and maintains independent positive/negative accumulators per residual channel. Fuse fast and slow evidence into the existing shared alarm/cooldown/rebaseline state machine, with exact legacy state loading when slow mode is disabled. Calibrate fast/slow candidates only on disjoint event logs, then replay the already completed six cross-task logs before launching any new training.

**Tech Stack:** Python 3.11, NumPy, pytest, Ruff, Pyright, JSONL artifacts, immutable DreamerV3 upstream snapshot.

## Global Constraints

- Never modify `/workspace/projectA/third_party/dreamerv3_upstream` or the desktop snapshot.
- Oracle metadata never enters observations, actions, replay, residuals, detector inputs, or losses.
- `slow_enabled=false` preserves existing fast detector event and checkpoint behavior.
- Existing `DetectorConfig` positional/keyword callers remain valid; new fields have defaults.
- Generated logs remain under ignored `outputs/`; tracked evidence contains only derived metrics, identities, and SHA256 digests.
- No new dependencies.
- Gate 4A hard criteria apply to both abrupt and gradual holdouts before universal detector claims: AUROC >= 0.85, false alarms <= 1/10k pre-shift transitions, no missed shift, median delay <= 500 steps from shift onset, and <=1 repeated post-shift alarm per shift.

---

### Task 1: Lock detector parity and slow-path contracts

**Files:**
- Modify: `tests/test_detector.py`
- Modify: `tests/test_detector_calibration.py`
- Create: `tests/test_multitimescale_detector.py`

**Interfaces:**
- Consume: existing `DetectorConfig`, `MultiChannelCUSUM`, `DetectorEvent`, and v2/v3 state fixtures.
- Produce: executable tests defining slow config validation, causal EWMA behavior, signed slow accumulators, shared cooldown, and disabled parity.

- [ ] **Step 1: Add disabled-parity regression tests**

  Add tests that instantiate `DetectorConfig()` and a legacy one-sided config, replay the existing synthetic residual trace, and assert event fields, diagnostics keys, and `state_dict()` remain identical to the pre-slow schema. Add a fixture that loads a v3 state and asserts `slow_enabled` defaults to false.

- [ ] **Step 2: Add failing slow-path tests**

  Add tests for:
  - `slow_enabled=True` rejects non-positive `slow_window`, non-finite/non-positive `slow_threshold`, negative `slow_drift`, invalid `slow_min_zscore`, and non-positive `slow_persistence`;
  - a constant signed z-score produces the expected causal EWMA sequence with `alpha=2/(slow_window+1)`;
  - a persistent positive and negative gradual trace increments only the matching slow accumulator;
  - fast and slow candidates share one boundary/cooldown state and cannot emit two boundaries for one shift;
  - slow state round-trips and a mismatched slow config fails before mutating state;
  - legacy v2/v3 state loads when slow mode is disabled.

  Run: `PYTHONPATH=src:. pytest -q tests/test_multitimescale_detector.py tests/test_detector.py`

  Expected: FAIL because the new config fields and slow state are not implemented.

- [ ] **Step 3: Commit the contract tests**

  Run: `git diff --check` and commit `test: specify multi-timescale detector contracts`.

### Task 2: Implement multi-timescale detector state and fusion

**Files:**
- Modify: `src/shift_dreamer/detector.py`
- Modify: `tests/test_detector.py`
- Modify: `tests/test_multitimescale_detector.py`

**Interfaces:**
- Add to `DetectorConfig`: `slow_enabled: bool=False`, `slow_window: int=32`, `slow_threshold: float=8.0`, `slow_drift: float=0.1`, `slow_min_zscore: float=0.25`, `slow_persistence: int=3`.
- Extend `CONFIG_FIELDS`, state schema, diagnostics validation, and config parsing without invalidating disabled legacy states.
- Keep `MultiChannelCUSUM.update(residuals, step) -> DetectorEvent` unchanged.

- [ ] **Step 1: Implement config validation and state versioning**

  Add exact validation for the six slow fields. Increment the new state schema version only for slow-enabled state. Keep v2/v3 loading paths mapped to `slow_enabled=False` and reject a slow-enabled config mismatch before assigning any internal state.

- [ ] **Step 2: Implement causal EWMA and slow signed accumulators**

  Add per-channel slow state containing `ewma`, `slow_pos`, `slow_neg`, and an initialized flag. During warmup update the reference and initialize EWMA without alarming. After warmup, update `slow_z = alpha*z + (1-alpha)*previous`, then update positive/negative slow accumulators using `slow_drift`. Do not update the reference while either fast or slow evidence is above its threshold.

- [ ] **Step 3: Fuse evidence through shared alarm state**

  Compute the winning path/channel score, use the winning path’s minimum z-score and persistence, and feed one candidate into the existing `armed`, `cooldown`, `min_dwell`, and rebaseline logic. Reset fast and slow accumulators together after a boundary. Add slow diagnostics only when enabled; preserve existing diagnostic keys when disabled.

- [ ] **Step 4: Run focused detector tests**

  Run: `PYTHONPATH=src:. pytest -q tests/test_detector.py tests/test_multitimescale_detector.py tests/test_detector_calibration.py`

  Expected: all focused tests pass, including legacy state fixtures and disabled parity.

- [ ] **Step 5: Run static checks and commit**

  Run: `ruff check src tests tools`, `pyright`, `python -m compileall -q src tests tools`, and `git diff --check`. Commit `feat: add multi-timescale signed detector`.

### Task 3: Extend artifact schemas and launcher/calibration grids

**Files:**
- Modify: `src/shift_dreamer/detector_calibration.py`
- Modify: `tools/calibrate_detector.py`
- Modify: `tools/run_detector_shift.py`
- Modify: `src/shift_dreamer/benchmark/entrypoint.py`
- Modify: `tests/benchmark/test_entrypoint.py`
- Modify: `tests/tools/test_run_detector_shift.py`
- Modify: `tests/tools/test_calibrate_shadow_detector.py`

**Interfaces:**
- `detector_config_from_file()` accepts the exact expanded detector schema.
- `run_detector_shift.py` exposes `--slow-enabled`, `--slow-window`, `--slow-threshold`, `--slow-drift`, `--slow-min-zscore`, and `--slow-persistence`.
- Calibration manifest grids accept every `DetectorConfig` field and preserve calibration/validation disjointness.

- [ ] **Step 1: Add failing schema/launcher tests**

  Test exact config parsing, digest changes when any slow field changes, command persistence of slow config, and acceptance of slow diagnostic keys by event validation. Test that a disabled config produces the same identity digest as before.

  Run: `PYTHONPATH=src:. pytest -q tests/benchmark/test_entrypoint.py tests/tools/test_run_detector_shift.py tests/tools/test_calibrate_shadow_detector.py`

  Expected: FAIL for missing slow fields and CLI flags.

- [ ] **Step 2: Implement expanded config persistence**

  Add the six fields to the exact JSON schema, launcher flags, `detector_config.json`, run identity digest, and upstream entrypoint patch. Keep `slow_enabled=false` output compatible with the existing detector launcher identity.

- [ ] **Step 3: Extend calibration validation**

  Accept slow diagnostic keys only when the event declares slow mode in its manifest/config. Keep oracle-term rejection and finite-value checks. Rank candidates on calibration only and retain `ranking_source: calibration` in validation output.

- [ ] **Step 4: Run focused launcher/calibration tests and commit**

  Run the focused pytest command from Step 1, then Ruff and compileall. Commit `feat: expose multi-timescale detector calibration`.

### Task 4: Replay existing six cross-task runs before new training

**Files:**
- Create: `tools/evaluate_multitimescale_screening.py`
- Create: `tests/tools/test_evaluate_multitimescale_screening.py`
- Create: `docs/gates/gate4a-shadow-reference-v2-manifest.json`
- Create: `docs/gates/gate4a-shadow-reference-v2.md`

**Interfaces:**
- `evaluate_multitimescale_screening.py` reads run directories and a frozen `DetectorConfig`, replays event logs without oracle leakage, and writes per-run metrics plus event SHA256 values.
- Report status is `PASS`, `FAIL_GRADUAL`, or `BLOCKED_INPUT`; no hand-authored metrics are accepted.

- [ ] **Step 1: Add failing artifact-evaluation tests**

  Test six-run manifest validation, event digest capture, abrupt/gradual shift-onset handling, oracle-key rejection, and status computation against synthetic logs.

- [ ] **Step 2: Implement artifact-only evaluator**

  Load event logs through `load_events()`, evaluate abrupt at the declared boundary and gradual at onset, reject missing checkpoints or nonzero exit codes, and compute status using the hard Gate 4A criteria. Never re-rank on these six screening runs.

- [ ] **Step 3: Replay the existing logs**

  Run the evaluator against `outputs/shadow-detector-v1/cross-task/` with the default slow config and record whether the current slow path is sufficient without new training.

- [ ] **Step 4: Commit the v2 evidence**

  Run focused tests, Ruff, Pyright, compileall, and manifest verification. Commit `docs: record multi-timescale detector screening`.

### Task 5: Independent calibration/holdout and decision gate

**Files:**
- Create: `docs/superpowers/plans/2026-07-23-multitimescale-detector-pilot.md`
- Modify: `docs/gates/gate4a-shadow-reference-v2.md`

**Interfaces:**
- Calibration manifest contains disjoint abrupt and gradual cases across all three DMC tasks.
- Validation cases use independent seeds/times and frozen calibration-only configs.

- [ ] **Step 1: Generate a disjoint calibration manifest**

  Use seed 0/1 calibration logs and seed 2/3 validation logs, with abrupt shift step 7,000 and gradual onset 6,000/end 8,000. Include fast-only and slow-enabled grid candidates.

- [ ] **Step 2: Run calibration-only ranking**

  Run `python tools/calibrate_shadow_detector.py --manifest <manifest> --output <report>` and confirm the report contains `ranking_source: calibration` for every validation candidate.

- [ ] **Step 3: Evaluate independent holdouts**

  Require every abrupt and gradual holdout to pass AUROC, false-alarm, missed-boundary, delay, and repeated-alarm thresholds. If any gradual holdout fails, mark the detector as scoped abrupt-only and do not launch the 220-320 paper matrix.

- [ ] **Step 4: Commit the decision evidence**

  Run full pytest, Ruff, Pyright, compileall, upstream manifest verification, and `git diff --check`. Commit `docs: record multi-timescale detector decision`.

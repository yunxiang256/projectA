# Detector Calibration and Holdout Evaluation Implementation Plan

> For agentic workers: REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Build a reproducible detector replay/calibration tool that ranks configurations on calibration traces and reports independent holdout metrics before Gate 1 production.

**Architecture:** Keep detector logic unchanged. Add a small pure-Python evaluator under src/shift_dreamer for loading oracle-free event logs, replaying MultiChannelCUSUM, computing boundary metrics and tie-aware AUROC, and ranking candidates. Add a CLI under tools that consumes a JSON split manifest and writes a canonical JSON report.

**Tech Stack:** Python 3.11 standard library, existing MultiChannelCUSUM, pytest, ruff, pyright.

## Global Constraints

- All edits target /workspace/projectA on branch feature/shift-dreamer-server; the original DreamerV3 checkout remains untouched.
- No runtime dependency may be added.
- Detector event logs must remain free of oracle metadata; shift steps are supplied only by the evaluation manifest.
- Calibration and validation paths must be disjoint and their SHA-256 digests must be recorded.
- Validation cases must not affect candidate ranking.
- Do not start the expensive Gate 1 production matrix until the holdout report is reviewed.

---

### Task 1: Replay and Metrics Core

**Files:**
- Create: src/shift_dreamer/detector_calibration.py
- Create: tests/test_detector_calibration.py

**Interfaces:**
- load_events(path: Path) -> tuple[dict[str, object], ...]
- evaluate_case(path: Path, shift_step: int, config: DetectorConfig, auc_horizon: int) -> dict[str, object]
- rank_configs(cases: tuple[CalibrationCase, ...], configs: tuple[DetectorConfig, ...], auc_horizon: int) -> tuple[dict[str, object], ...]

- [ ] Write failing tests for schema validation, delay/false-alarm metrics, tie-aware AUROC, split disjointness, and deterministic ranking.
- [ ] Run pytest tests/test_detector_calibration.py -q and verify the new tests fail for missing symbols.
- [ ] Implement the smallest pure functions and immutable CalibrationCase dataclass.
- [ ] Run focused tests and then ruff check.
- [ ] Commit feat: add detector calibration replay metrics.

### Task 2: Calibration CLI and Launcher Configuration

**Files:**
- Create: tools/calibrate_detector.py
- Modify: tools/run_detector_shift.py
- Create: tests/tools/test_calibrate_detector.py
- Modify: tests/tools/test_run_detector_shift.py

- [ ] Write failing CLI and launcher tests.
- [ ] Run focused tests and verify expected failures.
- [ ] Implement manifest parsing, path disjointness, candidate-grid expansion, JSON report writing, and the two missing launcher flags.
- [ ] Run focused tests, then the complete test suite and static checks.
- [ ] Commit feat: make detector calibration reproducible.

### Task 3: Server Holdout Run and Gate Decision

- [ ] Generate a manifest from the completed 50k pilot and 10k smoke logs plus an independent seed run.
- [ ] Run calibration ranking on the calibration split.
- [ ] Run selected candidates on validation and record AUROC, false alarms, delays, repeats.
- [ ] Write an evidence report and do not launch Gate 1 unless thresholds pass.

### Task 4: Final Verification

- [ ] Run pytest, ruff, pyright, compileall, and preflight.
- [ ] Review diff/history and update the progress ledger.

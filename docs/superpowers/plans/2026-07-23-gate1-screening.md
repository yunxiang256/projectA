# Gate 1 Screening Matrix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide a deterministic, resumable Gate 1 launcher for DreamerV3 versus SHIFT-Dreamer across Cartpole, Walker, and Cheetah, two shift schedules, and three seeds.

**Architecture:** Keep `run_shift_baseline.py` and `run_detector_shift.py` as the only training owners. A new matrix tool creates a manifest of immutable run specifications, validates the exact 36-case count, and optionally executes one or all cases sequentially. Each case retains its own identity-aware output directory.

**Tech Stack:** Python 3.11, argparse, JSON, existing SHIFT schedule and identity helpers, pytest.

## Global Constraints

- Write only under `/workspace/projectA`; never modify `third_party/dreamerv3_upstream`.
- Use fixed tasks `dmc_cartpole_swingup`, `dmc_walker_walk`, `dmc_cheetah_run`.
- Use shifts `abrupt` and `gradual`, factor `mass`, scale `1.5`.
- Use seeds `0`, `1`, `2` and methods `dreamerv3-shift-benchmark`, `shift-dreamer-trainable-adapter`.
- Default Gate 1 smoke length is 500 steps; production screening length is configurable.

### Task 1: Matrix specification

**Files:**
- Create: `tools/run_gate1_screening.py`
- Test: `tests/tools/test_run_gate1_screening.py`

- [ ] Write tests for deterministic 36-case expansion, unique case IDs, and rejection of unsupported task/shift inputs.
- [ ] Run the focused tests and confirm the missing launcher fails.
- [ ] Implement `build_gate1_cases()` and `write_manifest()` using existing schedule constructors and JSON serialization.
- [ ] Implement `--dry-run`, `--index`, and `--all` modes without changing existing launchers.
- [ ] Run focused tests, Ruff, and Pyright.

### Task 2: One-case CUDA validation

**Files:**
- Modify: `tools/run_gate1_screening.py`
- Create: `docs/gates/gate-01-screening-manifest.json`

- [ ] Generate the 36-case manifest on the server with fixed configuration hashes.
- [ ] Execute index `0` for the baseline and SHIFT-Dreamer cases at 500 steps.
- [ ] Require exit code `0`, checkpoint presence, and identity/config agreement before marking a case complete.
- [ ] Record the output directories and measured final metrics in the manifest.

### Task 3: Screening handoff

**Files:**
- Create: `docs/gates/gate-01-screening.md`

- [ ] Summarize completed cases, failed cases, and exact command templates.
- [ ] Keep the matrix ready for 36-case execution on 2-3 RTX 4090 GPUs.
- [ ] Run the full regression suite and commit the launcher plus manifest tooling.

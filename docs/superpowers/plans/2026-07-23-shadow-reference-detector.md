# Shadow-Reference Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace weak online posterior residuals with an oracle-free shadow-reference, prior-predictive, two-sided detector and validate it before production experiments.

**Architecture:** Extend CUSUM with signed positive/negative state. Add a host-side shadow policy wrapper that reuses the compiled JAX policy with separately checkpointed parameters/carry, synchronises in stable regimes, and freezes on suspicion. Emit prior residuals and evaluate shadow/control contrasts through an artifact-only calibration tool.

**Tech Stack:** Python 3.11, JAX 0.4.33, Ninjax, Elements, NumPy, pytest, Ruff, Pyright; no new dependencies.

## Global Constraints

- Never modify `/workspace/projectA/third_party/dreamerv3_upstream` or the desktop snapshot.
- Oracle metadata never enters observations, actions, replay, residuals, detector inputs, or losses.
- `shadow_reference.enabled=false` preserves DreamerV3 parity.
- Generated runs stay under ignored `outputs/`; calibration and holdout identities/digests are disjoint.
- Each task passes focused pytest, Ruff, Pyright, compileall, and manifest verification before commit.

---

### Task 1: Signed two-sided CUSUM

**Files:** Modify `src/shift_dreamer/detector.py` and `tests/test_detector.py`.

**Interfaces:** Add `two_sided: bool = False` to `DetectorConfig`; preserve one-sided behavior/state loading; add versioned positive/negative state and signed diagnostics.

- [ ] Add failing tests for negative-only shifts, positive/negative round trips, one-sided parity, and config mismatch rejection.
- [ ] Run `pytest -q tests/test_detector.py -k 'signed or state or parity'` and observe failure.
- [ ] Implement separate positive/negative accumulators, largest-magnitude event selection, JSON-compatible state, and finite/non-negative validation.
- [ ] Run detector pytest, Ruff, Pyright, compileall; commit `feat: add two-sided detector evidence`.

### Task 2: Prior-predictive residuals

**Files:** Modify `src/shift_dreamer/online_residuals.py` and `tests/test_online_residuals.py`.

**Interfaces:** Add `PRIOR_RESIDUAL_KEYS = ("residual/prior_dynamics", "residual/prior_observation", "residual/prior_reward")`, plus `prior_feature(dyn, carry, action)`, `prior_observation_residual(...)`, and `prior_reward_residual(...)`; keep existing residual keys.

- [ ] Add failing fake RSSM/decoder/reward tests for previous carry/action and per-element NLL normalization.
- [ ] Run focused tests and verify the helpers are absent.
- [ ] Implement prior feature construction through `dyn.imagine(..., single=True)`, finite scalar normalization, and project-owned extras without oracle reads.
- [ ] Run residual tests, Ruff, Pyright, compileall, manifest check; commit `feat: emit prior-predictive residuals`.

### Task 3: Shadow reference policy wrapper

**Files:** Create `src/shift_dreamer/shadow_reference.py`; modify `src/shift_dreamer/detecting_agent.py` and `tests/test_detecting_agent.py`; create `tests/test_shadow_reference.py`.

**Interfaces:** Create `ShadowConfig`, `ShadowReference`, and `ShadowReference.policy(carry, obs, control_outs) -> (shadow_carry, shadow_outs)`; make `DetectingAgent` accept optional shadow config.

- [ ] Add fake-agent tests for independent carry, periodic sync, freeze-on-probability, rebaseline, checkpoint round trip, disabled mode, and missing private-hook errors.
- [ ] Run focused tests and observe absent API failure.
- [ ] Implement `_policy`/`_stack`/`_split`/`_seeds` bridge, device locks, signed log contrasts, stable-only sync, reference-age diagnostics, and oracle-key rejection.
- [ ] Extend wrapper save/load with `shadow_reference` schema and retain legacy checkpoints.
- [ ] Run focused plus detector/residual tests, static checks, compileall, manifest check; commit `feat: add checkpointed shadow reference path`.

### Task 4: Launcher and calibration protocol

**Files:** Modify `src/shift_dreamer/benchmark/entrypoint.py` and `tools/run_detector_shift.py`; create `tools/calibrate_shadow_detector.py` and `tests/tools/test_calibrate_shadow_detector.py`.

**Interfaces:** Parse exact shadow keys, include them in config digests, route prior contrasts into two-sided CUSUM, and report disjoint calibration/holdout IDs and event digests.

- [ ] Add failing tests for config parsing, split disjointness, oracle-free validation, tie-aware AUROC, and calibration-only ranking.
- [ ] Implement CLI flags `--shadow-sync-interval`, `--shadow-freeze-probability`, `--shadow-rebaseline-dwell`, `--two-sided`; persist `shadow_config.json` before subprocess start.
- [ ] Implement cached JSONL loading, finite/schema checks, false-alarm rate, delay, repeats, and tie-aware AUROC.
- [ ] Run full non-GPU tests/static checks and manifest check; commit `feat: calibrate shadow detector without holdout leakage`.

### Task 5: Independent server pilot and Gate 4A update

**Files:** Create ignored `outputs/shadow-detector-v1/`; create `docs/gates/gate4a-shadow-reference-v1.md` and its manifest.

- [ ] Run seed-0 calibration at step 25,000 and two independent 10k holdouts at distinct seeds/times; record commands, environment, config digests, and event SHA256 values.
- [ ] Rank on calibration only and evaluate the frozen choice on both holdouts.
- [ ] Generate artifact-only evidence; mark PASS only if all preregistered metrics pass, otherwise document NOT READY and do not start Gate 1 production.
- [ ] Run full pytest, Ruff, Pyright, compileall, preflight, manifest verification, and `git diff --check`; commit evidence and verification.

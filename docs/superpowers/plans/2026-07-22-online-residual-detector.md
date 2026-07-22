# Online DreamerV3 Residual Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Emit real online DreamerV3 dynamics, observation, and reward residuals and feed them into a checkpointable per-environment Page-CUSUM detector without modifying the immutable upstream snapshot or leaking oracle shift metadata.

**Architecture:** A project-owned DreamerV3 model subclass computes three scalar residuals inside the JAX policy graph. A host-side facade owns one `MultiChannelCUSUM` per environment, converts residual batches into sequential detector events, writes non-oracle JSONL evidence, and delegates training and reporting to the upstream JAX agent. The benchmark entrypoint installs this agent path only when an explicit detector configuration is supplied, leaving existing baseline behavior unchanged.

**Tech Stack:** Python 3.11, DreamerV3 3.3.1 snapshot, JAX 0.4.33, Ninjax, NumPy, pytest 8.4.1, Ruff 0.12.5, Pyright 1.1.403.

## Global Constraints

- `/workspace/projectA` on branch `feature/shift-dreamer-server` is the source of truth.
- `third_party/dreamerv3_upstream` remains byte-for-byte unchanged; `verify_manifest()` must return no errors after every task.
- Oracle `regime_id`, factor, scale, schedule boundary, and schedule digest must never enter observations, actions, agent extras, replay, residuals, detector inputs, or losses.
- The online residual definitions are: unclipped posterior-to-prior RSSM KL per stochastic factor, posterior-conditioned reconstruction NLL per observation element, and posterior-conditioned reward NLL.
- Detector state stays on the Python host, outside JAX/JIT, with one independent detector and monotonic transition counter per environment.
- Episode resets skip one detector update but do not erase the accepted regime; environment schedules continue across episode resets.
- All replay fields have fixed scalar shapes and explicit NumPy dtypes.
- No new Python dependency is added.
- Existing baseline and shift-benchmark launchers remain behaviorally unchanged when detector integration is disabled.

## File Structure

- `src/shift_dreamer/detector.py`: versioned detector state serialization and restoration.
- `src/shift_dreamer/online_residuals.py`: residual scalar helpers and the project-owned DreamerV3 model subclass factory.
- `src/shift_dreamer/detecting_agent.py`: host-side per-environment detector facade, event schema, checkpoint handling, and JSONL writer.
- `src/shift_dreamer/benchmark/entrypoint.py`: optional agent patch installed after verified upstream import.
- `tools/run_detector_shift.py`: identity-aware detector smoke launcher.
- `tools/write_detector_gate_report.py`: artifact-only Gate 4 report generator.
- `tests/test_detector.py`: detector state round-trip and invalid-state tests.
- `tests/test_online_residuals.py`: residual normalization and subclass contract tests.
- `tests/test_detecting_agent.py`: reset, multi-environment, boundary, logging, and checkpoint tests.
- `tests/benchmark/test_entrypoint.py`: opt-in agent patch and immutable baseline tests.
- `tests/tools/test_run_detector_shift.py`: command/config identity tests.
- `tests/tools/test_write_detector_gate_report.py`: evidence rejection and PASS report tests.
- `docs/gates/gate-04-online-residuals.md`: generated server smoke evidence.

---

### Task 1: Versioned Detector State

**Files:**
- Modify: `src/shift_dreamer/detector.py`
- Modify: `tests/test_detector.py`

**Interfaces:**
- Consumes: existing `MultiChannelCUSUM`, `_ChannelState`, and `CHANNELS`.
- Produces: `MultiChannelCUSUM.state_dict() -> dict[str, object]` and `MultiChannelCUSUM.load_state_dict(state: Mapping[str, object]) -> None`.

- [ ] **Step 1: Write failing state round-trip tests**

Add tests that drive a detector through baseline samples, a first persistent shift, and post-boundary rebaseline; serialize it; restore a new detector with the same configuration; then assert identical state dictionaries and identical future `DetectorEvent` values through a second shift. Add a separate test that replaces `channels` with a missing-channel mapping and expects `ValueError("detector state channels")`.

```python
def test_detector_state_round_trip_preserves_future_events() -> None:
    config = DetectorConfig(
        warmup_steps=10, threshold=5.0, drift=0.5,
        min_dwell=5, cooldown=10,
    )
    detector = MultiChannelCUSUM(config)
    for step in range(50):
        value = 0.1 if step < 20 else 5.0
        detector.update(residuals(dynamics=value), step)
    restored = MultiChannelCUSUM(config)
    restored.load_state_dict(detector.state_dict())
    assert restored.state_dict() == detector.state_dict()
    for step in range(50, 80):
        value = 5.0 if step < 60 else 9.0
        assert restored.update(residuals(dynamics=value), step) == detector.update(
            residuals(dynamics=value), step
        )
```

- [ ] **Step 2: Verify the tests fail for missing methods**

Run: `pytest -q tests/test_detector.py -k state`
Expected: FAIL because `state_dict` and `load_state_dict` do not exist.

- [ ] **Step 3: Implement an atomic version-1 state schema**

The state contains exactly `version`, `config`, `channels`, `last_step`, `last_boundary`, `armed`, `stable_count`, and `rebaseline_values`. Store every `DetectorConfig` field, every `_ChannelState` field, and each dwell deque as JSON-compatible scalars/lists. Parse and validate into local objects before assigning any instance field. Reject mismatched configuration, non-finite floats, negative counts/CUSUM/M2, unknown versions, non-exact channel sets, and dwell windows longer than `min_dwell`.

- [ ] **Step 4: Run focused and full validation**

Run:

```bash
pytest -q tests/test_detector.py
ruff check src/shift_dreamer/detector.py tests/test_detector.py
pyright src/shift_dreamer/detector.py
python -m compileall -q src/shift_dreamer/detector.py tests/test_detector.py
```

Expected: all detector tests pass, Ruff passes, and Pyright reports 0 errors.

- [ ] **Step 5: Commit**

```bash
git add src/shift_dreamer/detector.py tests/test_detector.py
git commit -m "feat: persist detector regime state"
```

---

### Task 2: Online Residual Model

**Files:**
- Create: `src/shift_dreamer/online_residuals.py`
- Create: `tests/test_online_residuals.py`

**Interfaces:**
- Consumes: a verified upstream `dreamerv3.agent.Agent` class supplied at runtime.
- Produces: `make_residual_agent_class(base_agent: type[Any]) -> type[Any]`, `RESIDUAL_KEYS`, and scalar extras named `residual/dynamics`, `residual/observation`, and `residual/reward`.

- [ ] **Step 1: Write failing residual normalization tests**

Use small fake distribution objects whose `.loss()` returns known `[B]` arrays. Assert reconstruction losses are divided by each observation space element count before averaging across keys. Assert dynamics KL is divided by `dyn.stoch`. Assert the generated subclass adds all residual and detector replay spaces and extends `policy_keys` to include `rew` while preserving `enc`, `dyn`, `dec`, and `pol`.

```python
def test_observation_residual_is_mean_nll_per_element() -> None:
    recons = {
        "vector": FakeOutput(np.array([8.0, 16.0], np.float32)),
        "image": FakeOutput(np.array([12.0, 24.0], np.float32)),
    }
    spaces = {
        "vector": SimpleNamespace(shape=(4,), dtype=np.float32),
        "image": SimpleNamespace(shape=(2, 3, 1), dtype=np.uint8),
    }
    result = observation_residual(recons, observations(), spaces)
    np.testing.assert_allclose(result, np.array([2.0, 4.0], np.float32))
```

- [ ] **Step 2: Verify tests fail for the absent module**

Run: `pytest -q tests/test_online_residuals.py`
Expected: FAIL with `ModuleNotFoundError: shift_dreamer.online_residuals`.

- [ ] **Step 3: Implement the residual helpers and subclass factory**

The generated model class overrides `policy()` using the upstream method's carry/action contract. It runs encoder and RSSM posterior update once, computes the unclipped stopped-posterior KL against `dyn._prior(feat["deter"])`, always runs the posterior-conditioned decoder, computes observation NLL using the same target transforms as upstream training, computes reward NLL with `self.rew(..., bdims=1)`, samples the policy action, and returns three `[B]` float residual arrays. It must not read schedule or oracle objects. Extend `policy_keys` to `r"^(enc|dyn|dec|rew|pol)/"` so the reward head is present on policy devices.

- [ ] **Step 4: Run focused checks**

Run:

```bash
pytest -q tests/test_online_residuals.py
ruff check src/shift_dreamer/online_residuals.py tests/test_online_residuals.py
pyright src/shift_dreamer/online_residuals.py
python -m compileall -q src/shift_dreamer/online_residuals.py tests/test_online_residuals.py
```

Expected: all focused tests pass and static checks are clean.

- [ ] **Step 5: Commit**

```bash
git add src/shift_dreamer/online_residuals.py tests/test_online_residuals.py
git commit -m "feat: emit online world model residuals"
```

---

### Task 3: Host-Side Sequential Detector Facade

**Files:**
- Create: `src/shift_dreamer/detecting_agent.py`
- Create: `tests/test_detecting_agent.py`

**Interfaces:**
- Consumes: an upstream JAX agent whose policy outputs `RESIDUAL_KEYS`, `DetectorConfig`, and the Task 1 state schema.
- Produces: `DetectingAgent(agent: Any, config: DetectorConfig, event_path: Path)`, detector replay fields, versioned wrapper checkpoints, and sorted compact JSONL event records.

- [ ] **Step 1: Write failing host-facade tests**

Use a fake inner agent that returns deterministic batched residual arrays. Cover two environments with independent shift times; assert one detector per environment, exact boundary steps, fixed output shapes/dtypes, no reset-time update, no state erasure on later `is_first`, and no keys containing `oracle`, `factor`, `scale`, or `schedule`. Round-trip `save()`/`load()` through an uninitialized facade, call `init_policy(2)`, and require future detector events to match. Read the JSONL file and assert every record contains exactly `step`, `env_index`, `residuals`, `change_probability`, `dominant_channel`, `boundary`, `regime`, and `diagnostics`.

- [ ] **Step 2: Verify the tests fail for the absent module**

Run: `pytest -q tests/test_detecting_agent.py`
Expected: FAIL with `ModuleNotFoundError: shift_dreamer.detecting_agent`.

- [ ] **Step 3: Implement the facade**

`init_policy(batch_size)` delegates first, then creates or restores exactly `batch_size` detectors. `policy()` delegates to the JAX agent, validates each residual as finite `[B]` float data, skips updates where `obs["is_first"]` is true, increments a per-environment transition counter otherwise, calls `MultiChannelCUSUM.update`, increments a detected regime counter only on accepted boundaries, and appends line-buffered JSONL evidence. Dominant channels use the fixed code mapping `mixed=0`, `dynamics=1`, `observation=2`, and `reward=3`. The facade adds these scalar replay fields: `detector/step` (`np.int64`), `detector/change_probability` (`np.float32`), `detector/dominant_channel` (`np.uint8`), `detector/boundary` (`np.bool_`), `detector/regime` (`np.int32`), `detector/{channel}_z` (`np.float32`), `detector/{channel}_cusum` (`np.float32`), `detector/armed` (`np.bool_`), and `detector/cooldown_remaining` (`np.float32`). All unspecified attributes and methods delegate to the wrapped agent.

Checkpoint format:

```python
{
    "base_agent": wrapped.save(),
    "shift_detector": {
        "version": 1,
        "steps": list[int],
        "regimes": list[int],
        "detectors": list[dict[str, object]],
    },
}
```

A legacy checkpoint without `shift_detector` loads into the wrapped agent and starts fresh detectors. A regex-based pretrained load never imports detector state.

- [ ] **Step 4: Run focused checks**

Run:

```bash
pytest -q tests/test_detecting_agent.py tests/test_detector.py
ruff check src/shift_dreamer/detecting_agent.py tests/test_detecting_agent.py
pyright src/shift_dreamer/detecting_agent.py
python -m compileall -q src/shift_dreamer/detecting_agent.py tests/test_detecting_agent.py
```

Expected: all focused tests and static checks pass.

- [ ] **Step 5: Commit**

```bash
git add src/shift_dreamer/detecting_agent.py tests/test_detecting_agent.py
git commit -m "feat: connect residuals to sequential detector"
```

---

### Task 4: Opt-In Upstream Runtime Bridge and Launcher

**Files:**
- Modify: `src/shift_dreamer/benchmark/entrypoint.py`
- Modify: `tests/benchmark/test_entrypoint.py`
- Create: `tools/run_detector_shift.py`
- Create: `tests/tools/test_run_detector_shift.py`

**Interfaces:**
- Consumes: `make_residual_agent_class`, `DetectingAgent`, verified upstream module, canonical `ShiftSchedule`, and detector JSON configuration.
- Produces: optional `--detector-config PATH`, `patch_upstream_make_agent(...)`, and identity method `shift-dreamer-online-detector`.

- [ ] **Step 1: Write failing opt-in patch tests**

Assert that the existing entrypoint does not replace `module.make_agent` without `--detector-config`. For the enabled path, use fake `module`, `agent_module`, and base agent classes; require temporary replacement of `agent_module.Agent` only during original `make_agent`, restoration even when construction raises, and a returned `DetectingAgent`. Assert the launcher identity includes every detector field and writes `detector_config.json` before invoking `python -m shift_dreamer.benchmark.entrypoint --detector-config ...`.

- [ ] **Step 2: Verify focused tests fail**

Run:

```bash
pytest -q tests/benchmark/test_entrypoint.py tests/tools/test_run_detector_shift.py
```

Expected: FAIL because the optional agent patch and launcher do not exist.

- [ ] **Step 3: Implement the runtime bridge**

Parse detector configuration with exact keys `warmup_steps`, `threshold`, `drift`, `min_dwell`, `cooldown`, and `hysteresis`. After upstream manifest verification and import, import `dreamerv3.agent`, create the residual subclass, temporarily install it while calling the original `module.make_agent`, restore the original class in `finally`, then wrap the constructed JAX agent with `DetectingAgent`. Write events to `<run-dir>/detector/events.jsonl`. Reject `random_agent=True` with a clear `ValueError`.

- [ ] **Step 4: Implement the identity-aware launcher**

Reuse `schedule_digest`, `config_digest`, `reserve_run`, and the existing subprocess conventions. Use output root `outputs/detector_runs`, one DMC proprio environment, the existing debug configuration, and the exact `DetectorConfig` defaults unless the six detector CLI flags override them. Persist `schedule.json`, `detector_config.json`, `config.json`, and `exit_code.txt`. Set `MUJOCO_GL=egl` only when unset.

- [ ] **Step 5: Run regression checks**

Run:

```bash
pytest -q tests/benchmark/test_entrypoint.py tests/tools/test_run_detector_shift.py tests/tools/test_run_shift_baseline.py
ruff check src tests tools
pyright
python -m compileall -q src tests tools
python -c "from pathlib import Path; from shift_dreamer.provenance import verify_manifest; errors=verify_manifest(Path('third_party/dreamerv3_upstream')); assert not errors, errors"
```

Expected: the new focused tests pass, all pre-existing launcher tests remain green, static checks pass, and the upstream manifest is clean.

- [ ] **Step 6: Commit**

```bash
git add src/shift_dreamer/benchmark/entrypoint.py tests/benchmark/test_entrypoint.py tools/run_detector_shift.py tests/tools/test_run_detector_shift.py
git commit -m "feat: launch online residual detection"
```

---

### Task 5: Real Server Smoke Gate and Artifact Report

**Files:**
- Create: `tools/write_detector_gate_report.py`
- Create: `tests/tools/test_write_detector_gate_report.py`
- Create: `docs/gates/gate-04-online-residuals.md`

**Interfaces:**
- Consumes: run directories containing canonical configs, `detector/events.jsonl`, oracle logs, exit codes, metrics, scores, and checkpoints.
- Produces: an artifact-only Gate 4 report that separates plumbing validity from final detector accuracy claims.

- [ ] **Step 1: Write failing report-validation tests**

Build fixtures for stationary, abrupt, and recurring schedules. Reject missing/non-finite residuals, non-monotonic detector steps, invalid dominant channels, missing checkpoints, non-zero exits, oracle keys in detector records, and configuration digest mismatches. Require PASS fixtures to report residual count, per-channel finite rate, accepted boundaries, oracle boundaries, detection delay, false alarms, event-log size, and policy FPS.

- [ ] **Step 2: Verify the report tests fail**

Run: `pytest -q tests/tools/test_write_detector_gate_report.py`
Expected: FAIL because `tools.write_detector_gate_report` does not exist.

- [ ] **Step 3: Implement artifact-only report generation**

The writer reads all measurements from files and never accepts hand-authored metrics. Gate 4A passes when the process exits 0, every non-reset transition has exactly three finite residuals, detector steps are monotonic per environment, event logs contain no oracle fields, checkpoints exist, and the upstream manifest is clean. Detection delay and false-alarm counts are reported but explicitly remain screening measurements until a frozen-checkpoint calibration run is available.

- [ ] **Step 4: Run a 200-step identity smoke on GPU 0**

Run:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_detector_shift.py \
  --task dmc_cartpole_swingup --seed 0 --steps 200 \
  --schedule-kind abrupt --factor mass --shift-step 100 --scale 1.5
```

Expected: exit code 0, 200 environment transitions, finite residual channels, a non-empty detector event log, metrics, scores, and checkpoint artifacts. This smoke proves plumbing only; it does not claim calibrated detection accuracy.

- [ ] **Step 5: Generate Gate 4 and run the complete server gate**

Run:

```bash
python tools/write_detector_gate_report.py \
  --runs outputs/detector_runs/* \
  --output docs/gates/gate-04-online-residuals.md
pytest -q
ruff check src tests tools
pyright
python -m compileall -q src tests tools
python tools/preflight.py
python -c "from pathlib import Path; from shift_dreamer.provenance import verify_manifest; errors=verify_manifest(Path('third_party/dreamerv3_upstream')); assert not errors, errors"
git diff --check
git status --short
```

Expected: Gate 4A PASS, all tests and static checks pass, preflight passes, manifest verification is clean, and only the generated Gate 4 report is uncommitted before the final commit.

- [ ] **Step 6: Commit**

```bash
git add tools/write_detector_gate_report.py tests/tools/test_write_detector_gate_report.py docs/gates/gate-04-online-residuals.md
git commit -m "test: verify online DreamerV3 residual plumbing"
```

---

## Completion Criteria

- The immutable upstream manifest is clean.
- Existing baseline and shift benchmark tests remain unchanged and pass.
- Real policy-time residuals are finite scalars with documented normalization.
- Detector state survives checkpoint save/load and remains independent per environment.
- Episode resets do not create detector boundaries or erase regime state.
- Detector and replay outputs contain no oracle metadata.
- A real CUDA DMC smoke run produces complete evidence and Gate 4A PASS.
- Final accuracy calibration is performed later on frozen, adequately trained checkpoints; Gate 4A makes no unsupported detection-performance claim.

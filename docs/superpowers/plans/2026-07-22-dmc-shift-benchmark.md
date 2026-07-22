# Deterministic DMC Shift Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic, immutable DMC dynamics-shift benchmark around the copied DreamerV3 snapshot and execute the first shifted DreamerV3 screening runs.

**Architecture:** A dependency-light schedule layer computes the exact shift state for every environment step. A generic physics controller mutates only supported MuJoCo model arrays from immutable baseline copies, while an outer environment wrapper records oracle-only shift metadata to a JSONL sidecar without exposing labels to DreamerV3. A custom entry point patches the copied upstream `make_env` function at runtime, leaving `third_party/dreamerv3_upstream` unchanged.

**Tech Stack:** Python 3.11, NumPy, dm-control 1.0.43, DreamerV3 3.3.1 snapshot, JAX 0.4.33, pytest 8.4.1, Ruff 0.12.5, Pyright 1.1.403.

## Global Constraints

- Never modify `C:\Users\yunxiang\Desktop\dreamerv3-main` or `third_party/dreamerv3_upstream`.
- Oracle regime identity, factor, scale, and boundary metadata must never enter DreamerV3 observations, actions, replay, or losses.
- Formal schedules are deterministic functions of environment step and serialized configuration only.
- A physics factor is always applied from an immutable baseline copy, never cumulatively from the previously shifted value.
- Environment reset actions do not reset the continual schedule clock.
- Gate 1 uses `dmc_cartpole_swingup`, `dmc_walker_walk`, and `dmc_cheetah_run`; schedules are abrupt mass scale 1.5 at step 1000 and gradual mass scale 1.0 to 1.5 over steps 750 through 1250; seeds are 0, 1, and 2.
- Every formal run uses one environment, 2000 steps, `MUJOCO_GL=egl`, JSONL logging, and immutable hash-named output directories.

---

### Task 1: Deterministic schedule model

**Files:**
- Create: `src/shift_dreamer/benchmark/__init__.py`
- Create: `src/shift_dreamer/benchmark/schedule.py`
- Create: `tests/benchmark/test_schedule.py`

**Interfaces:**
- Produces: `ShiftSegment`, `ShiftState`, `ShiftSchedule`, `abrupt_schedule()`, `gradual_schedule()`, `recurring_schedule()`, and `schedule_digest()`.

- [ ] **Step 1: Write failing schedule tests**

```python
from shift_dreamer.benchmark.schedule import (
    abrupt_schedule,
    gradual_schedule,
    recurring_schedule,
    schedule_digest,
)


def test_abrupt_schedule_changes_once_at_exact_step() -> None:
    schedule = abrupt_schedule("mass", shift_step=1000, scale=1.5)
    assert schedule.state(999).scale == 1.0
    assert schedule.state(999).boundary is False
    assert schedule.state(1000).scale == 1.5
    assert schedule.state(1000).boundary is True
    assert schedule.state(1001).regime_id == 1


def test_gradual_schedule_is_linear_and_boundary_marked_once() -> None:
    schedule = gradual_schedule("mass", start_step=750, end_step=1250, scale=1.5)
    assert schedule.state(750).scale == 1.0
    assert schedule.state(750).boundary is True
    assert schedule.state(1000).scale == 1.25
    assert schedule.state(1250).scale == 1.5


def test_recurring_schedule_reuses_regime_identity() -> None:
    schedule = recurring_schedule("friction", first_step=500, second_step=1000, scale=0.6)
    assert [schedule.state(x).regime_id for x in (0, 500, 1000)] == [0, 1, 0]


def test_schedule_digest_is_stable() -> None:
    left = abrupt_schedule("mass", 1000, 1.5)
    right = abrupt_schedule("mass", 1000, 1.5)
    assert schedule_digest(left) == schedule_digest(right)
```

- [ ] **Step 2: Run the tests and verify missing-module failure**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_schedule.py -v`

Expected: collection fails because `shift_dreamer.benchmark.schedule` does not exist.

- [ ] **Step 3: Implement immutable schedules**

Use frozen dataclasses. Validate non-negative segment starts, strictly positive factory transition steps, ordered steps, finite positive scales, and factors in `{"mass", "friction", "gravity", "actuator_gain"}`. Step 0 is the stable baseline regime and is not a valid factory transition boundary. `ShiftSchedule.state(step)` returns a frozen `ShiftState(step, regime_id, factor, scale, boundary)`. Serialize with sorted compact JSON and use the first 12 SHA-256 hex characters for `schedule_digest()`.

- [ ] **Step 4: Run focused tests and static compilation**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_schedule.py -v`

Run: `python -m compileall -q src/shift_dreamer/benchmark tests/benchmark`

Expected: all schedule tests pass and compilation exits 0.

- [ ] **Step 5: Commit**

```powershell
git add src/shift_dreamer/benchmark tests/benchmark
git commit -m "feat: add deterministic shift schedules"
```

---

### Task 2: Baseline-relative MuJoCo physics controller

**Files:**
- Create: `src/shift_dreamer/benchmark/physics.py`
- Create: `tests/benchmark/test_physics.py`

**Interfaces:**
- Consumes: a dm-control-like `physics` object with `model.body_mass`, `model.geom_friction`, `model.opt.gravity`, and `model.actuator_gainprm` arrays.
- Produces: `PhysicsShiftController.apply(factor: str, scale: float) -> None` and `restore() -> None`.

- [ ] **Step 1: Write failing fake-physics tests**

```python
from types import SimpleNamespace
import numpy as np
from shift_dreamer.benchmark.physics import PhysicsShiftController


def fake_physics():
    model = SimpleNamespace(
        body_mass=np.array([0.0, 1.0, 2.0]),
        geom_friction=np.array([[1.0, 0.1, 0.01], [2.0, 0.2, 0.02]]),
        opt=SimpleNamespace(gravity=np.array([0.0, 0.0, -9.81])),
        actuator_gainprm=np.array([[1.0, 0.0], [2.0, 0.0]]),
    )
    return SimpleNamespace(model=model)


def test_mass_shift_is_baseline_relative_not_cumulative() -> None:
    physics = fake_physics()
    controller = PhysicsShiftController(physics)
    controller.apply("mass", 1.5)
    controller.apply("mass", 2.0)
    np.testing.assert_allclose(physics.model.body_mass, [0.0, 2.0, 4.0])


def test_restore_recovers_every_supported_factor() -> None:
    physics = fake_physics()
    controller = PhysicsShiftController(physics)
    for factor in ("mass", "friction", "gravity", "actuator_gain"):
        controller.apply(factor, 0.5)
    controller.restore()
    np.testing.assert_allclose(physics.model.body_mass, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(physics.model.opt.gravity, [0.0, 0.0, -9.81])
```

- [ ] **Step 2: Verify RED**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_physics.py -v`

Expected: import fails because `benchmark.physics` does not exist.

- [ ] **Step 3: Implement the controller**

Copy every supported array at construction. `apply()` first restores all arrays, then multiplies only the selected baseline array by the requested finite positive scale. Preserve zero world-body mass naturally. Reject unsupported factors with `ValueError`.

- [ ] **Step 4: Verify GREEN and commit**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_physics.py -v`

```powershell
git add src/shift_dreamer/benchmark/physics.py tests/benchmark/test_physics.py
git commit -m "feat: add baseline-relative DMC physics shifts"
```

---

### Task 3: Oracle-isolated shifted environment wrapper

**Files:**
- Create: `src/shift_dreamer/benchmark/env.py`
- Create: `tests/benchmark/test_env.py`

**Interfaces:**
- Consumes: a wrapped upstream environment, `ShiftSchedule`, and an oracle JSONL path.
- Produces: `ShiftedEnv` whose `obs_space`, `act_space`, and observations exactly match the wrapped environment.

- [ ] **Step 1: Write failing wrapper tests**

Tests use a fake wrapper chain ending in an object with `_dmenv.physics`. Assert: observations are byte-for-byte unchanged; the schedule clock advances only for non-reset actions; reset does not reset the clock; the controller receives the expected scale; oracle JSONL contains `step`, `regime_id`, `factor`, `scale`, and `boundary`; none of those keys occur in observations.

- [ ] **Step 2: Verify RED**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_env.py -v`

Expected: import fails because `benchmark.env` does not exist.

- [ ] **Step 3: Implement wrapper and physics discovery**

Traverse `_env` and `env` attributes with cycle detection until an object exposing `_dmenv.physics` is found. Apply the current state before each non-reset transition. Write one compact, sorted JSON object per transition and flush after boundary records. Delegate unknown attributes to the wrapped environment. Never add oracle keys to observations or spaces.

- [ ] **Step 4: Verify GREEN and commit**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_env.py -v`

```powershell
git add src/shift_dreamer/benchmark/env.py tests/benchmark/test_env.py
git commit -m "feat: add oracle-isolated shifted DMC wrapper"
```

---

### Task 4: Runtime entry point and immutable shift launcher

**Files:**
- Create: `src/shift_dreamer/benchmark/entrypoint.py`
- Create: `tools/run_shift_baseline.py`
- Create: `tests/benchmark/test_entrypoint.py`
- Create: `tests/tools/test_run_shift_baseline.py`

**Interfaces:**
- Produces: `patch_upstream_make_env(module, schedule, run_dir)`, `shift_baseline_config()`, and `run_shift_baseline()`.

- [ ] **Step 1: Write failing launcher tests**

Assert the entry point wraps every upstream environment index with a distinct oracle path; the launcher verifies the upstream manifest before reservation; `config.json` includes the complete schedule and schedule digest; duplicate runs are rejected; the subprocess command invokes `python -m shift_dreamer.benchmark.entrypoint`; and the subprocess environment defaults `MUJOCO_GL` to `egl` without overriding an explicit user value.

- [ ] **Step 2: Verify RED**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/benchmark/test_entrypoint.py tests/tools/test_run_shift_baseline.py -v`

Expected: imports fail because the entry point and launcher do not exist.

- [ ] **Step 3: Implement entry point**

Parse `--upstream`, `--schedule`, `--run-dir`, and a `--` separator. Insert the verified upstream root into `sys.path`, import `dreamerv3.main`, replace its global `make_env` with a closure that calls the original and then returns `ShiftedEnv`, and forward the remaining arguments unchanged to `dreamerv3.main.main()`.

- [ ] **Step 4: Implement launcher**

Reuse `RunIdentity`, `config_digest`, `reserve_run`, and `require_verified_upstream`. Write `schedule.json` before starting the subprocess. Use method `dreamerv3-shift-benchmark`. Include task, seed, steps, `envs=1`, schedule configuration, schedule digest, profile `cu12`, and logger outputs in the identity configuration. Write `exit_code.txt` on return.

- [ ] **Step 5: Verify GREEN, full local regression, and commit**

Run: `$env:PYTHONPATH='src'; python -m pytest -q`

Run: `python -m compileall -q src tests tools`

```powershell
git add src/shift_dreamer/benchmark tools/run_shift_baseline.py tests/benchmark tests/tools/test_run_shift_baseline.py
git commit -m "feat: add immutable shifted DreamerV3 launcher"
```

---

### Task 5: Server smoke gate and screening manifest

**Files:**
- Create: `tools/write_shift_gate_report.py`
- Create: `tests/tools/test_write_shift_gate_report.py`
- Create during execution: `docs/gates/gate-02-shift-benchmark.md`

**Interfaces:**
- Consumes: shift run directories and oracle JSONL sidecars.
- Produces: an evidence-only report containing task, seed, schedule digest, boundary count, final scale, episode score, policy FPS, and artifact status.

- [ ] **Step 1: Test report validation**

Fixtures must prove that missing scores, missing oracle logs, wrong boundary counts, non-zero exits, or missing checkpoints reject report generation. Valid fixtures produce PASS rows without hand-authored measurements.

- [ ] **Step 2: Implement and locally verify report generation**

Run: `$env:PYTHONPATH='src'; python -m pytest tests/tools/test_write_shift_gate_report.py -v`

- [ ] **Step 3: Deploy accepted commits to `/workspace/projectA` and verify runtime**

Run on the server:

```bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python tools/preflight.py
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest -q
/root/miniconda3/envs/shift-dreamer/bin/ruff check src tests tools
PATH=/root/.vscode-server/cli/servers/Stable-5264f2156cbcd7aea5fd004d29eaa10209155d66/server:$PATH \
  /root/miniconda3/envs/shift-dreamer/bin/pyright \
  --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python
```

- [ ] **Step 4: Run two Cartpole smoke experiments**

Run abrupt and gradual mass schedules for seed 0 with 2000 steps. Expected: exit 0, exactly one oracle boundary for each schedule, non-empty score and metrics files, and at least one checkpoint.

- [ ] **Step 5: Run Gate 1 screening matrix**

After smoke approval, run 18 shifted DreamerV3 baselines: three tasks times two schedules times three seeds. Pin one worker per GPU with `CUDA_VISIBLE_DEVICES=0,1,2`; each worker executes its assigned seed sequentially.

- [ ] **Step 6: Generate evidence report and run final verification**

Generate `docs/gates/gate-02-shift-benchmark.md` only from artifacts. Then run full pytest, Ruff, Pyright, compileall, upstream manifest verification, `git diff --check`, and confirm every run has exit code 0.

- [ ] **Step 7: Commit evidence**

```powershell
git add tools/write_shift_gate_report.py tests/tools/test_write_shift_gate_report.py docs/gates/gate-02-shift-benchmark.md
git commit -m "test: establish deterministic DMC shift benchmark gate"
```

---

## Completion Gate

- [ ] The copied upstream manifest remains clean.
- [ ] Stationary scale 1.0 is tensor-identical to the unshifted physics model.
- [ ] Abrupt and gradual schedule boundaries occur at the declared steps.
- [ ] Oracle metadata never appears in DreamerV3 observations or replay-facing spaces.
- [ ] All 18 shifted baseline runs exit 0 with complete artifacts.
- [ ] The generated Gate 2 report contains no hand-edited measurements.
- [ ] Only after this gate passes may detector and SHIFT-Dreamer model implementation begin.

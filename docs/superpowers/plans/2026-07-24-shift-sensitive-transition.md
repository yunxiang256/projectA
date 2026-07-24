# Shift-Sensitive Latent Transition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional action-conditioned shift-sensitive latent transition objective, train one frozen Cartpole pilot checkpoint, and evaluate it with the existing oracle-free Latent Gate protocol.

**Architecture:** Keep third_party/dreamerv3_upstream immutable. Add a pure configuration/loss module, an Agent wrapper that augments the upstream world-model loss only when enabled, CLI wiring that records the configuration digest, and a bounded pilot/evidence runner that reuses the existing latent artifact evaluator.

**Tech Stack:** Python 3.11, JAX, NinJax, NumPy, dataclasses, pytest, Ruff, Pyright, existing DreamerV3 benchmark bridge.

## Global Constraints

- Never modify third_party/dreamerv3_upstream.
- With ShiftSensitiveConfig.enabled=false, preserve the existing Agent interface, policy outputs, checkpoint loading, residual detector, and latent artifact schema.
- The auxiliary module must not read schedule, factor, regime, label, oracle, or shift-step metadata.
- Train-only auxiliary parameters are frozen during eval_only checkpoint runs.
- Use the shift-dreamer conda environment on the server for all validation.
- Do not launch Gate 1 or the 220--320-run matrix before the independent Latent Gate passes.
- Do not select loss weights or detector thresholds using the held-out shift stream.

---

### Task 1: Define the shift-sensitive objective

**Files:**
- Create: src/shift_dreamer/shift_sensitive_transition.py
- Test: tests/test_shift_sensitive_transition.py

**Interfaces:**
- `ShiftSensitiveConfig(enabled: bool = False, transition_weight: float = 0.1, delta_weight: float = 0.05, hidden_dim: int = 128, rank: int = 0)`
- `transition_feature(feat: Mapping[str, Any]) -> jax.Array`
- `huber_loss(prediction: jax.Array, target: jax.Array, delta: float = 1.0) -> jax.Array`
- `action_conditioned_targets(posterior: jax.Array) -> tuple[jax.Array, jax.Array]`
- `ShiftSensitiveTransition(config: ShiftSensitiveConfig)`
- `auxiliary_losses(module, posterior, action, prior_next, posterior_next, mask) -> dict[str, jax.Array]`

- [ ] **Step 1: Write failing tests.** Cover config validation, deterministic RSSM feature flattening, odd/mismatched dimensions, Huber behavior, transition target stop-gradient semantics, masked mean normalization, and exact zero losses when disabled.

- [ ] **Step 2: Run the focused tests and confirm failure.**

Run:

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/test_shift_sensitive_transition.py -q
~~~

Expected: collection or assertion failures because the module does not exist.

- [ ] **Step 3: Implement the minimal pure objective and NinJax module.**

The module must concatenate the current posterior feature and flattened action,
predict the next feature with a small MLP/low-rank projection, and return
finite scalar losses named `transition` and `delta`. Targets are always
wrapped with `jax.lax.stop_gradient`; mask values are broadcast over feature
dimensions before reduction.

- [ ] **Step 4: Run focused tests and static checks.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/test_shift_sensitive_transition.py -q
/root/miniconda3/envs/shift-dreamer/bin/ruff check src/shift_dreamer/shift_sensitive_transition.py tests/test_shift_sensitive_transition.py
/root/miniconda3/envs/shift-dreamer/bin/python -m pyright --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python src/shift_dreamer/shift_sensitive_transition.py tests/test_shift_sensitive_transition.py
~~~

Expected: all tests pass, Ruff clean, Pyright zero errors.

- [ ] **Step 5: Commit the objective module.**

~~~bash
cd /workspace/projectA
git add src/shift_dreamer/shift_sensitive_transition.py tests/test_shift_sensitive_transition.py
git commit -m "feat: add shift-sensitive latent transition objective"
~~~

---

### Task 2: Wrap the upstream Agent without changing parity behavior

**Files:**
- Create: src/shift_dreamer/shift_sensitive_agent.py
- Modify: src/shift_dreamer/benchmark/entrypoint.py
- Test: tests/test_shift_sensitive_agent.py

**Interfaces:**
- `make_shift_sensitive_agent_class(base_agent: type[Any], config: ShiftSensitiveConfig) -> type[Any]`
- `ShiftSensitiveAgent.loss(carry, obs, prevact, training) -> tuple[Any, tuple[Any, Any, Any, Any]]`
- `ShiftSensitiveAgent.policy(...)` delegates unchanged to the base class.

- [ ] **Step 1: Write parity and enabled-path failing tests.** Use a fake base Agent whose `loss` returns the upstream four-tuple. Assert disabled mode returns identical loss/outs/metrics and does not add module parameters. Assert enabled mode adds `loss/shift_transition` and `loss/shift_delta`, keeps finite values, and leaves the policy output keys unchanged.

- [ ] **Step 2: Run the focused tests to confirm failure.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/test_shift_sensitive_agent.py -q
~~~

Expected: import or assertion failures because the wrapper does not exist.

- [ ] **Step 3: Implement the wrapper.**

The wrapper must call `super().loss` first, obtain `outs["repfeat"]`, and compute
the action-conditioned prior/posterior auxiliary terms with the configured
weights. It returns the upstream loss plus
`config.transition_weight * transition_loss +
config.delta_weight * delta_loss`. It adds only diagnostic metrics and loss
entries under the `shift/` namespace. When disabled, it returns the upstream
tuple byte-for-byte where practical and does not instantiate the auxiliary
module.

The wrapper must add its module to the existing optimizer module list only in
enabled mode. It must not change `policy_keys`, `ext_space`, latent artifact
keys, or detector outputs.

- [ ] **Step 4: Add benchmark-boundary selection tests.**

Extend `tests/benchmark/test_entrypoint.py` to verify that
`patch_upstream_make_agent` selects the wrapper only when a valid
shift-sensitive configuration is provided and rejects negative weights or
malformed configuration fields before starting a run.

- [ ] **Step 5: Run the focused test and static suite.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/test_shift_sensitive_agent.py tests/benchmark/test_entrypoint.py -q
/root/miniconda3/envs/shift-dreamer/bin/ruff check src tests tools
/root/miniconda3/envs/shift-dreamer/bin/python -m pyright --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python -p .
~~~

Expected: all focused tests pass, Ruff clean, Pyright zero errors.

- [ ] **Step 6: Commit the wrapper integration.**

~~~bash
cd /workspace/projectA
git add src/shift_dreamer/shift_sensitive_agent.py src/shift_dreamer/benchmark/entrypoint.py tests/test_shift_sensitive_agent.py tests/benchmark/test_entrypoint.py
git commit -m "feat: wrap Dreamer agent with optional shift loss"
~~~

---

### Task 3: Add reproducible CLI/configuration wiring

**Files:**
- Modify: src/shift_dreamer/benchmark/entrypoint.py
- Modify: tools/run_detector_shift.py
- Test: tests/tools/test_run_detector_shift.py
- Test: tests/benchmark/test_entrypoint.py

**Interfaces:**
- `shift_sensitive_config_from_file(path: Path) -> ShiftSensitiveConfig`
- `detector_shift_config(..., shift_sensitive_config: ShiftSensitiveConfig | None = None) -> dict[str, Any]`
- CLI option `--shift-sensitive-config PATH`

- [ ] **Step 1: Write failing parser and identity tests.** Verify exact required fields, default disabled behavior, stable JSON serialization, config digest changes when either weight changes, and rejection of unknown keys, negative weights, zero hidden dimensions, or malformed JSON.

- [ ] **Step 2: Run parser tests and confirm failure.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/tools/test_run_detector_shift.py tests/benchmark/test_entrypoint.py -q
~~~

Expected: failures for the missing CLI/configuration interface.

- [ ] **Step 3: Implement config file parsing and subprocess propagation.**

The launcher writes `shift_sensitive_config.json` into the reserved run directory,
adds the normalized config to the run identity before `reserve_run`, passes
`--shift-sensitive-config` to the benchmark bridge, and records the same
configuration in `config.json`. Omitting the option must produce the exact
existing method/config identity path.

- [ ] **Step 4: Run parser, identity, and static checks.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/tools/test_run_detector_shift.py tests/benchmark/test_entrypoint.py -q
/root/miniconda3/envs/shift-dreamer/bin/ruff check src tests tools
/root/miniconda3/envs/shift-dreamer/bin/python -m pyright --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python -p .
~~~

Expected: all tests pass, Ruff clean, Pyright zero errors.

- [ ] **Step 5: Commit the reproducibility wiring.**

~~~bash
cd /workspace/projectA
git add src/shift_dreamer/benchmark/entrypoint.py tools/run_detector_shift.py tests/tools/test_run_detector_shift.py tests/benchmark/test_entrypoint.py
git commit -m "feat: record shift-sensitive pilot configuration"
~~~

---

### Task 4: Preserve latent artifacts and add end-to-end smoke coverage

**Files:**
- Modify: src/shift_dreamer/detecting_agent.py
- Modify: src/shift_dreamer/latent_transition.py
- Test: tests/test_detecting_agent.py
- Test: tests/test_latent_transition.py
- Create: tools/validate_shift_sensitive_checkpoint.py

**Interfaces:**
- `validate_checkpoint_artifact(run_dir: Path, latent_artifact_dir: Path) -> dict[str, object]`
- Existing `LatentTransitionWriter` and `load_latent_records` schemas remain backward compatible.

- [ ] **Step 1: Write failing artifact smoke tests.** Verify an enabled wrapper can emit the existing vector fields plus optional scalar reward residual, disabled runs emit no new latent keys, records remain strictly monotonic, and forbidden metadata is rejected.

- [ ] **Step 2: Run artifact tests and confirm any missing integration failure.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/test_detecting_agent.py tests/test_latent_transition.py -q
~~~

Expected: failures only for new enabled-wrapper artifact assertions.

- [ ] **Step 3: Implement validation tool and keep writer schema stable.**

The validator checks exit code, checkpoint existence, artifact count, vector
dimensions, optional scalar fields, monotonic steps, SHA-256 digests, and that
the upstream tree has no diff. It must fail closed on empty or malformed
artifacts and must never inspect oracle files to infer a detector result.

- [ ] **Step 4: Run artifact tests and static checks.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/test_detecting_agent.py tests/test_latent_transition.py -q
/root/miniconda3/envs/shift-dreamer/bin/ruff check src tests tools
/root/miniconda3/envs/shift-dreamer/bin/python -m pyright --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python -p .
~~~

Expected: all tests pass, Ruff clean, Pyright zero errors.

- [ ] **Step 5: Commit the smoke validator.**

~~~bash
cd /workspace/projectA
git add src/shift_dreamer/detecting_agent.py src/shift_dreamer/latent_transition.py tests/test_detecting_agent.py tests/test_latent_transition.py tools/validate_shift_sensitive_checkpoint.py
git commit -m "test: validate shift-sensitive checkpoint artifacts"
~~~

---

### Task 5: Run the bounded pilot and record the Gate decision

**Files:**
- Create: tools/run_shift_sensitive_pilot.py
- Create: docs/gates/shift-sensitive-latent-pilot.md
- Test: tests/tools/test_run_shift_sensitive_pilot.py

**Interfaces:**
- `run_shift_sensitive_pilot(upstream: Path, output_root: Path, config: ShiftSensitiveConfig) -> Path`
- `write_shift_sensitive_report(...) -> Path`

- [ ] **Step 1: Write failing pilot-plan tests.** Assert the launcher creates separate stationary train/calibration/control and held-out mass paths, uses one frozen checkpoint for all eval-only runs, records the configuration digest, and refuses to run when the upstream tree is modified or when the output identity already exists.

- [ ] **Step 2: Run pilot-plan tests and confirm failure.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest tests/tools/test_run_shift_sensitive_pilot.py -q
~~~

Expected: failures because the pilot launcher does not exist.

- [ ] **Step 3: Implement the bounded pilot launcher.**

Use one seed (2), Cartpole only, stationary pretraining, and a fixed
eval-only checkpoint. Produce stationary calibration, independent stationary
control, and abrupt mass-shift artifacts. Reuse
tools.evaluate_latent_transition with frozen defaults and write all paths,
hashes, counts, metrics, and the explicit Gate decision to the report.

- [ ] **Step 4: Run the pilot on the server.**

~~~bash
cd /workspace/projectA
export PYTHONPATH=src:.
export MUJOCO_GL=egl
/root/miniconda3/envs/shift-dreamer/bin/python tools/run_shift_sensitive_pilot.py   --upstream third_party/dreamerv3_upstream   --output-root outputs/shift-sensitive-pilot-20260724   --task dmc_cartpole_swingup   --seed 2   --pretrain-steps 5000   --eval-steps 3000   --shift-step 1000
~~~

Expected: a reserved run directory, one frozen checkpoint, valid latent JSONL
artifacts for stationary and mass-shift streams, and a report with
passes_latent_gate either true or false. A false result is retained as a
research blocker and does not trigger Gate 1.

- [ ] **Step 5: Verify the pilot evidence.**

~~~bash
cd /workspace/projectA
/root/miniconda3/envs/shift-dreamer/bin/python tools/validate_shift_sensitive_checkpoint.py --run-dir outputs/shift-sensitive-pilot-20260724/...
/root/miniconda3/envs/shift-dreamer/bin/python -m pytest -q
/root/miniconda3/envs/shift-dreamer/bin/ruff check src tests tools
/root/miniconda3/envs/shift-dreamer/bin/python -m pyright --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python -p .
~~~

Expected: validator passes structurally; full tests, Ruff, and Pyright pass.
The report itself determines promotion, not the validator.

- [ ] **Step 6: Record the result and commit the pilot evidence.**

~~~bash
cd /workspace/projectA
git add tools/run_shift_sensitive_pilot.py tests/tools/test_run_shift_sensitive_pilot.py docs/gates/shift-sensitive-latent-pilot.md
git commit -m "docs: record shift-sensitive latent pilot"
~~~

## Plan self-review

- Spec coverage: objective module, disabled parity, enabled wrapper, no-oracle
  artifact contract, deterministic configuration, pilot protocol, acceptance
  gates, and risk mitigations are each covered by Tasks 1--5.
- Placeholder scan: no TODO, TBD, or unspecified implementation steps remain.
- Type consistency: ShiftSensitiveConfig is defined in Task 1 and consumed by
  Tasks 2, 3, and 5; the wrapper and CLI signatures are explicit.
- Stop condition: any failed AUROC, false-alarm, delay, or stationary-control
  criterion keeps the research branch Gate-blocked.

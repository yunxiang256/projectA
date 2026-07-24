# Distributional Latent Representation V3 Implementation Plan

> For agentic workers: REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans (recommended). Steps use checkbox syntax for tracking.

Goal: Export and evaluate an oracle-free distributional RSSM transition representation that can pass the latent detector gate before any large-scale SHIFT-Dreamer training.

Architecture: Keep V1 latent artifacts and the upstream Dreamer untouched. Add a focused V3 artifact module, extend the local residual wrapper to export RSSM logits and deterministic states, and evaluate robust deterministic plus categorical divergence channels with a frozen stationary reference bank. PhysicsAnchor error export is optional and only enabled for representation pilots.

Tech Stack: Python 3.11, JAX, NumPy, dataclasses, pytest, Ruff, Pyright, and the shift-dreamer conda environment.

## Global Constraints

- Never modify third_party/dreamerv3_upstream.
- Detector code must not read oracle schedule metadata or shift labels.
- Preserve V1 artifact loading and DreamerV3 disabled-path parity.
- Do not launch Gate 1 or the 220--320-run matrix before the V3 latent gate passes.
- All server validation uses /root/miniconda3/envs/shift-dreamer/bin/python.

### Task 1: V3 artifact contract

Files:
- Create: src/shift_dreamer/distributional_latent.py
- Test: tests/test_distributional_latent.py

Interfaces:
- DistributionalLatentRecord
- DistributionalLatentWriter(path, overwrite=False)
- load_distributional_records(path)
- flatten_logits(logits)
- categorical_js_divergence(prior_logits, posterior_logits)

- [ ] Write failing tests for valid records, monotonic steps, finite vectors, exact dimensions, forbidden terms, logits flattening, and symmetric zero/non-zero JS divergence.
- [ ] Run pytest tests/test_distributional_latent.py -q and confirm the failure is due to the missing module.
- [ ] Implement the dataclass, strict parser, JSONL writer, loader, flattening, and numerically stable JS divergence.
- [ ] Run the targeted tests and ruff check src tests.
- [ ] Commit feat: add distributional latent artifact contract.

### Task 2: Export RSSM distribution parameters

Files:
- Modify: src/shift_dreamer/online_residuals.py
- Modify: src/shift_dreamer/detecting_agent.py
- Modify: tests/test_online_residuals.py
- Modify: tests/test_detecting_agent.py

Interfaces:
- Add latent/prior_deter_next, latent/posterior_deter_next,
  latent/prior_logits_next, and latent/posterior_logits_next outputs.
- Add distributional_latent_artifact_dir as an opt-in facade argument.

- [ ] Add tests asserting the new output keys are absent when the V3 flag is disabled and contain finite, dimensionally valid arrays when enabled.
- [ ] Run the targeted tests and confirm they fail before implementation.
- [ ] Export feat[deter] and feat[logit] without sampling or oracle fields; keep existing V1 outputs unchanged.
- [ ] Write V3 records through the new writer only when the opt-in directory is set.
- [ ] Run targeted tests, then the full existing online-residual test group.
- [ ] Commit feat: export distributional RSSM transitions.

### Task 3: Distributional evaluator

Files:
- Create: tools/evaluate_distributional_latent.py
- Test: tests/tools/test_evaluate_distributional_latent.py

Interfaces:
- DistributionalLatentEvalConfig
- evaluate_distributional_latent(train_path, calibration_path, eval_path, shift_step, config) -> dict[str, object]

- [ ] Write synthetic tests for stationary false alarms, shifted AUROC, missing boundaries, deterministic output, and per-channel metrics.
- [ ] Run the targeted tests and confirm the missing evaluator failure.
- [ ] Implement frozen reference-bank calibration, robust channel scaling, JS divergence, Page-CUSUM boundaries, SHA-256 hashes, and passes_latent_gate.
- [ ] Ensure shift_step is used only by the evaluator to score labels and never enters records or detector state.
- [ ] Run targeted tests, Ruff, compileall, and Pyright.
- [ ] Commit feat: add distributional latent evaluator.

### Task 4: Existing-checkpoint smoke and gate report

Files:
- Create: tools/run_distributional_latent_pilot.py
- Modify: docs/gates/gate4a-checkpointed-protocol-decision.md
- Create: docs/gates/distributional-latent-v3-pilot.md

- [ ] Add a runner that exports train, calibration, held-out shift, and three stationary control artifacts from an eval-only frozen checkpoint.
- [ ] Validate every artifact before evaluation and write a protocol manifest with config and hashes.
- [ ] Run a 300-step Cartpole smoke on GPU 2 only; do not start Gate 1.
- [ ] Record AUROC, false alarms, delay, artifact validity, and the explicit promotion decision.
- [ ] Run full pytest, Ruff, compileall, and Pyright.
- [ ] Commit feat: run distributional latent pilot.

### Task 5: PhysicsAnchor representation pilot if smoke fails

Files:
- Modify: src/shift_dreamer/shift_sensitive_agent.py
- Modify: src/shift_dreamer/online_residuals.py
- Create: tools/run_physics_anchor_representation_pilot.py
- Test: tests/test_physics_anchor_export.py

- [ ] Add a failing test for finite, stop-gradient position/velocity prediction-error export and disabled-path parity.
- [ ] Export only optional error channels when ShiftSensitiveConfig.enabled is true.
- [ ] Run three 5k-step Cartpole seeds with fixed config, one held-out shift factor, and independent stationary controls.
- [ ] Promote the representation only if every gate criterion passes; otherwise document the blocker and keep all large-scale experiments blocked.
- [ ] Commit feat: export physics anchor representation diagnostics.

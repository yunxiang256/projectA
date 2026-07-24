# Cross-Seed Pooled Frozen Reference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task with verification checkpoints.

**Goal:** Add a deterministic leave-one-seed-out pooled frozen-reference evaluator and run it on the existing three-seed PhysicsAnchor artifacts without new training.

**Architecture:** Extract record-based evaluation from the existing path-based distributional evaluator, preserving the current single-bank API. Add a focused pilot runner that loads one train/calibration split per seed, builds disjoint pooled banks for each held-out seed, evaluates stationary control and shift streams with a frozen threshold, and emits a hash-auditable report. Keep all oracle/schedule metadata outside the evaluator boundary.

**Tech Stack:** Python 3.11, dataclasses, pathlib, JSONL artifact loader, NumPy, pytest, Ruff, Pyright.

## Global Constraints

- Never modify `/workspace/projectA/third_party/dreamerv3_upstream`.
- No oracle, schedule, regime, factor, label, or shift metadata may enter fitting, calibration, or scoring.
- `shift_step` is the zero-based evaluation-local transition index; artifact global steps are report-only.
- No online reference updates or held-out threshold tuning.
- Existing single-bank evaluator behavior and reports must remain compatible.
- Do not launch Gate 1 or the 220--320-run matrix.
- All modifications and experiments occur on the server under `/workspace/projectA`.

---

### Task 1: Extract a tested record-based distributional evaluator

**Files:**
- Modify: `tools/evaluate_distributional_latent.py`
- Test: `tests/tools/test_evaluate_distributional_latent.py`

**Interfaces:**
- Add `evaluate_distributional_latent_records(train, calibration, evaluation, shift_step, config=None) -> dict[str, object]`.
- Keep `evaluate_distributional_latent(train_path, calibration_path, eval_path, shift_step, config=None)` as the public path API; it loads records, computes path hashes, and delegates.

- [ ] **Step 1: Write the failing test**

Add a test that constructs three in-memory record lists with artifact steps offset by 4,000 and calls `evaluate_distributional_latent_records` with `shift_step=20`. Assert AUROC is at least 0.85, delay is present, and the gate passes. This proves the new API uses evaluation order rather than absolute artifact steps.

- [ ] **Step 2: Run the focused test to verify it fails**

Run:

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_distributional_latent.py -k records
```

Expected: collection or attribute failure because the record-based function does not exist.

- [ ] **Step 3: Implement the minimal extraction**

Move the current body after JSONL loading into:

```python
def evaluate_distributional_latent_records(
    train: Sequence[DistributionalLatentRecord],
    calibration: Sequence[DistributionalLatentRecord],
    evaluation: Sequence[DistributionalLatentRecord],
    shift_step: int | None,
    config: DistributionalLatentEvalConfig | None = None,
) -> dict[str, object]:
    # reuse _ReferenceBank, _aggregate, _boundaries, and local-index labels
```

The path API must call the record API, then add `train_count`, `calibration_count`,
`evaluation_count`, and the three existing SHA-256 fields. The record API must
validate non-empty inputs and preserve the current metric keys.

- [ ] **Step 4: Run focused tests**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_distributional_latent.py
```

Expected: all existing and new evaluator tests pass.

- [ ] **Step 5: Commit**

```bash
git add tools/evaluate_distributional_latent.py tests/tools/test_evaluate_distributional_latent.py
git commit -m "refactor: expose record-based latent evaluation"
```

### Task 2: Add strict LOSO artifact membership and pooled-bank construction

**Files:**
- Create: `tools/evaluate_cross_seed_pooled_reference.py`
- Test: `tests/tools/test_evaluate_cross_seed_pooled_reference.py`

**Interfaces:**
- Add immutable `SeedArtifact` with `seed: int`, `stationary_path: Path`, `shift_path: Path`.
- Add `build_loso_banks(artifacts: Sequence[SeedArtifact], held_out_seed: int) -> tuple[tuple[DistributionalLatentRecord, ...], tuple[DistributionalLatentRecord, ...], SeedArtifact]`.
- Add `evaluate_loso_artifacts(artifacts, config=None, shift_step=300) -> dict[str, object]`.

- [ ] **Step 1: Write failing membership and leakage tests**

Create three temporary stationary artifacts with 200 records each and one shift artifact per seed. Assert `build_loso_banks` returns exactly 200 pooled train records and 200 pooled calibration records for the held-out seed, and that no record step/hash from the held-out stationary file appears in either bank. Add a duplicate-path test that raises `ValueError("artifact paths must be unique")`.

- [ ] **Step 2: Run tests to verify failure**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_cross_seed_pooled_reference.py
```

Expected: import failure because the module and functions do not exist.

- [ ] **Step 3: Implement strict artifact loading and LOSO construction**

Use `load_distributional_records` for every file. Split each stationary stream as `records[:100]` and `records[100:200]`; reject fewer than 200 records. Compute SHA-256 for every path, reject duplicate paths or duplicate hashes, and require unique seed IDs. For held-out seed `s`, concatenate only the other seeds' train and calibration tuples. Return the held-out `SeedArtifact` unchanged for control/shift evaluation.

- [ ] **Step 4: Run membership and leakage tests**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_cross_seed_pooled_reference.py -k "membership or duplicate"
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tools/evaluate_cross_seed_pooled_reference.py tests/tools/test_evaluate_cross_seed_pooled_reference.py
git commit -m "feat: add leave-one-seed-out pooled banks"
```

### Task 3: Implement the frozen LOSO evaluator and deterministic report

**Files:**
- Modify: `tools/evaluate_cross_seed_pooled_reference.py`
- Test: `tests/tools/test_evaluate_cross_seed_pooled_reference.py`

**Interfaces:**
- `evaluate_loso_artifacts` returns `schema_version`, `protocol`, `seed_reports`, `passes_latent_gate`, and per-seed `train_hashes`, `calibration_hashes`, `held_out_hashes`, `shift`, and `stationary_control`.

- [ ] **Step 1: Write failing metric and determinism tests**

Using synthetic artifacts where the shifted suffix changes logits and physics error, call `evaluate_loso_artifacts` twice with the same inputs. Assert the held-out seed report contains `channel_auroc`, `false_alarm_rate_per_10k`, `first_detection_delay`, and `passes_latent_gate`, and assert the serialized JSON is byte-identical across runs.

- [ ] **Step 2: Run tests to verify failure**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_cross_seed_pooled_reference.py -k "metrics or deterministic"
```

Expected: failure because `evaluate_loso_artifacts` is incomplete.

- [ ] **Step 3: Implement frozen evaluation**

For every held-out seed, call `evaluate_distributional_latent_records` twice: pooled train/calibration versus the held-out stationary artifact with `shift_step=None`, and pooled train/calibration versus the held-out shift artifact with `shift_step=300`. Add sorted path/hash membership to the report. Set the overall gate only when every held-out seed passes both reports. Do not inspect oracle files or update reference state.

- [ ] **Step 4: Verify deterministic tests**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_cross_seed_pooled_reference.py
```

Expected: all pooled evaluator tests pass.

- [ ] **Step 5: Commit**

```bash
git add tools/evaluate_cross_seed_pooled_reference.py tests/tools/test_evaluate_cross_seed_pooled_reference.py
git commit -m "feat: evaluate frozen cross-seed reference gate"
```

### Task 4: Add the server pilot entrypoint and gate report

**Files:**
- Modify: `tools/evaluate_cross_seed_pooled_reference.py`
- Create: `docs/gates/gate4a-cross-seed-pooled-reference.md`
- Test: `tests/tools/test_evaluate_cross_seed_pooled_reference.py`

**Interfaces:**
- CLI: `python tools/evaluate_cross_seed_pooled_reference.py --input-root PATH --output PATH --seeds 0,1,2 --shift-step 300`.
- Exit code 0 only when all three held-out seeds pass; exit code 1 for a valid negative gate result; nonzero schema errors for invalid input.

- [ ] **Step 1: Write failing CLI/report test**

Invoke `main([...])` against temporary artifacts and assert it writes a sorted JSON report, returns 0 for passing synthetic data, and returns 1 for a valid failing report. Assert the report contains no forbidden metadata terms (`oracle`, `schedule`, `regime`, `factor`, `label`, `shift`) in evaluator-produced artifact payloads.

- [ ] **Step 2: Run test to verify failure**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_cross_seed_pooled_reference.py -k cli
```

Expected: failure because the CLI is not implemented.

- [ ] **Step 3: Implement CLI and report writer**

Parse the input seed directories, locate exactly one `latent_stationary/*.jsonl` and one `latent_shift/*.jsonl` per seed, call `evaluate_loso_artifacts`, write `json.dumps(report, indent=2, sort_keys=True) + "\n"`, and return the gate exit code. Write the gate markdown report from the measured JSON only; explicitly state that no new GPU training was used.

- [ ] **Step 4: Run CLI tests**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q tests/tools/test_evaluate_cross_seed_pooled_reference.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add tools/evaluate_cross_seed_pooled_reference.py tests/tools/test_evaluate_cross_seed_pooled_reference.py docs/gates/gate4a-cross-seed-pooled-reference.md
git commit -m "feat: add cross-seed pooled reference pilot"
```

### Task 5: Run the existing-artifact gate and complete verification

**Files:**
- Modify: `docs/gates/gate4a-checkpointed-protocol-decision.md`
- Create: `outputs/physics-anchor-representation-pilot-v3-retry-20260724/report.loso-pooled.json`

- [ ] **Step 1: Run the LOSO pilot without GPU training**

```bash
cd /workspace/projectA
source /root/miniconda3/etc/profile.d/conda.sh
conda activate shift-dreamer
PYTHONPATH=/workspace/projectA:/workspace/projectA/src python tools/evaluate_cross_seed_pooled_reference.py \
  --input-root outputs/physics-anchor-representation-pilot-v3-retry-20260724 \
  --output outputs/physics-anchor-representation-pilot-v3-retry-20260724/report.loso-pooled.json \
  --seeds 0,1,2 --shift-step 300
```

Expected: command completes using existing artifacts only; exit 0 means all gates pass, exit 1 is an auditable negative result and blocks promotion.

- [ ] **Step 2: Append measured results to the gate decision**

Record all three held-out AUROC, physics channel AUROC, false-alarm rates, delays, report hash, and the promotion decision. Do not omit a failing seed.

- [ ] **Step 3: Run the complete verification suite**

```bash
PYTHONPATH=/workspace/projectA:/workspace/projectA/src pytest -q
ruff check src tests tools
python -m compileall -q src tools tests
pyright --pythonpath /root/miniconda3/envs/shift-dreamer/bin/python -p .
```

Expected: zero test failures, zero Ruff errors, successful compilation, and zero Pyright errors.

- [ ] **Step 4: Commit the measured gate record**

```bash
git add docs/gates/gate4a-checkpointed-protocol-decision.md
git commit -m "docs: record cross-seed pooled reference gate"
```

- [ ] **Step 5: Stop condition**

If any held-out seed or stationary control fails, do not launch new training. Record the negative result and prepare a separate representation-redesign spec.

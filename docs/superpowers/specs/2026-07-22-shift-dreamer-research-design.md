# SHIFT-Dreamer Research Design

**Date:** 2026-07-22

**Status:** Approved design, pending implementation plan

**Workspace:** `C:\Users\yunxiang\Desktop\projectA`

**Upstream source:** `C:\Users\yunxiang\Desktop\dreamerv3-main` (read-only)

**Working paper title:** *Diagnose, Adapt, and Imagine Reliably: Continual World Models under Open-World Environment Shifts*

## 1. Objective

Build a publication-grade extension of DreamerV3 for continual reinforcement learning under unannounced environment shifts. The method, provisionally named **SHIFT-Dreamer**, should detect when and what kind of shift occurred, selectively adapt the world model, reuse knowledge when regimes recur or combine, and reduce actor-critic updates based on unreliable imagined trajectories.

The intended outcome is a complete SCI journal submission package rather than an algorithm prototype:

- a precise problem definition and reproducible benchmark protocol;
- a coherent method with multiple technically connected contributions;
- strong baselines, ablations, statistical analysis, and efficiency reporting;
- a self-contained codebase and experiment artifact in `projectA`;
- a manuscript, appendix, figures, and reproducibility documentation.

Publication in a specific quartile cannot be guaranteed. The design maximizes the controllable factors: novelty, methodological coherence, experimental evidence, reproducibility, and a realistic completion path for two to three RTX 4090 GPUs over four to six months.

## 2. Research Question

Let the environment be a sequence of partially observable decision processes whose latent regime changes over time. The learner is not given regime identifiers, change times, or change types.

The primary question is:

> Can a Dreamer-style agent diagnose unannounced environment shifts, update only the affected world-model knowledge, reuse previous knowledge under recurring or compositional shifts, and avoid policy degradation while its imagination is temporarily unreliable?

The work studies three shift sources:

1. **Dynamics shifts:** mass, friction, damping, gravity, actuator strength, or related transition parameters.
2. **Observation shifts:** delay, dropout, occlusion, camera, background, or observation noise.
3. **Reward shifts:** goal location, reward weights, or control-cost weights without an explicit task label.

Four schedules are required:

1. **Abrupt:** `A -> B`.
2. **Gradual:** continuous interpolation from `A` to `B`.
3. **Recurring:** `A -> B -> A -> C`.
4. **Compositional:** previously observed factors appear in a new combination.

## 3. Hypotheses

### H1: Diagnosability

Residuals from different world-model heads contain enough information to detect shifts and distinguish the dominant affected channel. In particular:

- prior-posterior mismatch is most sensitive to dynamics inconsistency;
- posterior-conditioned reconstruction residual is most sensitive to observation inconsistency;
- posterior-conditioned reward residual is most sensitive to reward inconsistency.

### H2: Selective adaptation

A shared RSSM backbone plus sparse low-rank residual adapters will recover after shifts faster and forget less than full-model fine-tuning, generic continual-learning regularization, or a single context-conditioned model.

### H3: Reuse and composition

Likelihood-based adapter retrieval and sparse top-k routing will reuse a previous adapter when a regime recurs and combine adapters when independently observed factors reappear together.

### H4: Reliable imagination

Uncertainty-weighted imagined losses will reduce harmful actor-critic updates immediately after a shift, improving post-shift return area under the curve and reducing performance collapse.

### H5: Generality

The method will improve aggregate results on both DeepMind Control Suite and Meta-World, including both state-based and selected visual-observation settings.

## 4. Contribution Structure

The paper will present one unified system with six connected contributions.

### C1. Open-world shift benchmark

A controlled benchmark and protocol for abrupt, gradual, recurring, and compositional shifts across dynamics, observation, and reward channels. The benchmark evaluates detection, recovery, forgetting, reuse, reliability, and cost rather than final return alone.

### C2. Multi-channel sequential diagnosis

A detector based on normalized RSSM, decoder, and reward residuals. Each channel uses a one-sided Page-CUSUM statistic with regime-specific reference statistics, hysteresis, minimum dwell time, and a switching cooldown.

Under a stationary sub-Gaussian residual assumption, the paper will target a proposition relating the threshold to false-alarm probability and relating expected detection delay to the shift magnitude. Empirical bootstrap calibration will be used because residual independence is not assumed in the implementation.

### C3. Compositional modular RSSM

A shared RSSM backbone with a fixed-capacity bank of sparse low-rank residual adapters. The router selects one or a small top-k set of adapters from a short context window.

- known regimes retrieve stable adapters by predictive likelihood;
- novel regimes allocate an unused slot with a zero-impact initialization;
- recurring regimes reactivate an old slot;
- compositional regimes use sparse mixtures of compatible adapters;
- exhausted capacity triggers an explicit merge policy and event log.

### C4. Uncertainty-aware imagination

A small ensemble of prior heads shares the RSSM core. Disagreement across prior logits estimates epistemic uncertainty during imagined rollouts. All trajectories are scanned to a static maximum horizon for JAX compatibility, while actor and value losses are weighted by cumulative uncertainty:

`w_h = exp(-beta * cumulative_uncertainty_h)`.

This produces an effective adaptive horizon without dynamic tensor shapes.

### C5. Boundary-aware continual replay

Detected regime identifiers and change boundaries are recorded with transitions. Sampling never crosses a detected boundary. A minimum memory quota is retained for stable regimes, while the remaining memory follows recency and predictive-error priorities.

### C6. Reproducible artifact

The repository will include the fixed upstream snapshot, provenance and hash manifests, deterministic shift schedules, experiment registry, resource reporting, statistical analysis, and scripts for regenerating tables and figures.

## 5. Scope and Non-Goals

### In scope

- DreamerV3-based online model-based reinforcement learning.
- DMC as the primary controlled benchmark.
- Meta-World as cross-domain validation.
- State observations for broad experiments and visual observations for a representative subset.
- Unknown shift time, type, and regime identity.
- Maximum adapter capacity `K` configured statically, defaulting to 8.

### Out of scope for the initial paper

- Minecraft-scale training.
- A full Atari benchmark.
- Real-robot deployment as a required result.
- Unlimited dynamic neural-module creation under JAX.
- Claims of universal causal identification of the true shift source.
- A guarantee of acceptance by a particular journal or quartile.

Real-robot or high-fidelity application validation may be added only after the core paper evidence is complete and if it does not delay submission.

## 6. Upstream Integration and Ownership

The original directory `C:\Users\yunxiang\Desktop\dreamerv3-main` must never be modified.

During implementation:

1. Copy the source snapshot once into `projectA/third_party/dreamerv3_upstream`.
2. Preserve `LICENSE`, copyright notices, README attribution, and package metadata.
3. Generate `UPSTREAM.json` containing the observed package version, source path, acquisition date, file manifest, and SHA256 hashes. The local snapshot has no `.git` metadata, so a commit hash must not be invented.
4. Keep the copied upstream snapshot unchanged after ingestion. CI verifies its hash manifest.
5. Derive the modifiable research implementation under `src/shift_dreamer`.
6. Run the official baseline directly from the unchanged copied snapshot.
7. Generate a file- and symbol-level upstream-to-method difference report.

The intended repository structure is:

```text
projectA/
  third_party/
    dreamerv3_upstream/
      dreamerv3/
      embodied/
      LICENSE
      UPSTREAM.json
  src/shift_dreamer/
    core/
      agent.py
      rssm.py
      train.py
    detector.py
    modular_rssm.py
    imagination.py
    regime_replay.py
    envs/
      dmc_shift.py
      metaworld_shift.py
    analysis/
  configs/
    method/
    shifts/
    experiments/
  experiments/
    launch.py
    registry.py
    collect.py
  analysis/
    statistics.py
    figures.py
  tests/
  docs/
```

## 7. Runtime Data Flow

1. The environment wrapper applies a pre-registered shift schedule. Oracle shift metadata is written only to evaluation logs and is not included in agent observations.
2. The encoder and RSSM update the posterior latent state.
3. The agent emits the three diagnostic residual channels and prior-head disagreement.
4. The sequential detector updates its statistics and may emit a boundary, dominant channel, and confidence.
5. The router scores stable adapters on a short context window. It reuses, combines, or allocates adapters according to predictive likelihood and the detector state.
6. The replay facade stores the transition, detected regime, boundary flag, and detector diagnostics in a regime-safe partition.
7. Training batches remain within one detected regime. The shared backbone, active adapters, and prediction heads are updated according to their configured plasticity masks.
8. Imagination uses the selected adapter mixture and uncertainty-weighted actor-value losses.
9. Checkpoints persist model parameters, detector state, router state, adapter occupancy, replay metadata, experiment configuration, and shift schedule identifiers.

## 8. Component Contracts

### 8.1 Shift environment wrappers

Inputs:

- base environment constructor;
- deterministic shift configuration;
- run seed and environment index.

Outputs:

- standard DreamerV3 observation and action spaces;
- hidden oracle metadata to a separate evaluator stream;
- reproducible shift application events.

The same configuration and seed must reproduce identical shift times and parameters.

### 8.2 Detector

Inputs:

- dynamics residual `e_dyn`;
- observation residual `e_obs`;
- reward residual `e_rew`;
- current accepted regime and stability state.

Outputs:

- `change_probability` or normalized alarm score;
- `dominant_channel` in `{dynamics, observation, reward, mixed}`;
- `boundary` boolean;
- per-channel detector diagnostics.

The detector updates reference statistics only during accepted stable periods. Hysteresis and minimum dwell time prevent rapid oscillation.

### 8.3 Adapter bank and router

The bank has static capacity `K` to satisfy JAX/JIT shape requirements. Each adapter is zero-initialized so allocation initially preserves the base model output. The router uses sparse top-k weights with a maximum active count fixed by configuration.

If capacity is exhausted, the system merges the closest pair among long-inactive adapters using validation-context likelihood. It must emit a structured capacity event; silent replacement is forbidden.

### 8.4 Regime replay

The replay API follows the upstream replay contract where possible. Its invariants are:

- a sampled sequence contains one detected regime only;
- a sequence never crosses a detected boundary;
- stable regimes retain a configurable minimum quota;
- total memory never exceeds the configured capacity;
- oracle regime labels never affect sampling in the main method.

### 8.5 Imagination controller

The controller receives per-step prior-head disagreement and returns stop-gradient loss weights with the same static time shape as the imagined trajectory. It must not change tensor shapes based on data.

## 9. Experimental Design

### 9.1 Primary DMC tasks

1. `walker_walk`
2. `cheetah_run`
3. `quadruped_walk`
4. `hopper_hop`
5. `finger_spin`
6. `cartpole_swingup`

### 9.2 Meta-World validation tasks

1. `reach-v3`
2. `push-v3`
3. `pick-place-v3`
4. `door-open-v3`

Task names and versions will be confirmed against the installed Meta-World release before configurations are frozen.

### 9.3 Shift factors

Dynamics factors:

- body or object mass;
- contact friction;
- gravity;
- actuator gain;
- joint damping where supported.

Observation factors:

- random observation delay;
- structured dropout or occlusion;
- camera or background changes for visual subsets;
- additive noise within a physically meaningful range.

Reward factors:

- goal position;
- success-distance weight;
- control-cost weight.

Each factor has in-range training values and held-out severity values. Compositional tests use factor combinations not observed during adapter acquisition.

### 9.4 Baselines

Required baseline families are:

1. Unmodified DreamerV3 from the copied upstream snapshot.
2. Full-model online fine-tuning.
3. Change-triggered model reset and retraining.
4. Replay with EWC or L2-SP continual regularization.
5. A task-aware or contextual Dreamer reproduction.
6. A latent dynamics residual adaptation baseline.
7. Oracle change-time and oracle regime-ID variants as upper bounds.

Capacity-matched versions must be used where SHIFT-Dreamer has more parameters. Baseline hyperparameter tuning receives a comparable budget.

### 9.5 Ablations

At minimum:

- no detector, fixed periodic routing;
- oracle detector;
- no shift-type diagnosis;
- one adapter only;
- no adapter reuse;
- hard single-adapter routing versus sparse top-k composition;
- no boundary-aware replay;
- no old-regime memory quota;
- single prior head;
- no uncertainty imagination weighting;
- adapter capacity `K` in `{2, 4, 8, 16}`;
- capacity-matched monolithic RSSM.

### 9.6 Metrics

Control:

- post-shift return area under the curve;
- interquartile mean normalized return;
- steps to recover 90% of pre-shift performance;
- worst-window performance after a shift.

Diagnosis:

- AUROC and area under precision-recall curve;
- false alarms per million environment steps;
- mean and distribution of detection delay;
- dominant-channel macro F1 and confusion matrix.

Continual learning:

- average forgetting;
- zero-shot recurring-regime recovery;
- forward and backward transfer;
- adapter reuse precision.

Model reliability:

- latent predictive negative log likelihood;
- reward and continuation calibration;
- ensemble disagreement calibration against rollout error;
- imagined-versus-real return error by horizon.

Efficiency:

- parameter growth;
- peak GPU memory;
- environment and training throughput;
- GPU hours and energy proxy when available;
- replay memory usage.

### 9.7 Statistics

- Three seeds are used only for screening.
- Final primary results use five seeds.
- Report stratified bootstrap 95% confidence intervals.
- Report interquartile mean, median, mean, probability of improvement, and performance profiles where appropriate.
- Use paired seeds and shift schedules whenever methods permit.
- Correct pre-declared multiple comparisons using Holm's procedure.
- Do not select reported tasks or seeds based on favorable outcomes.
- Archive raw per-seed metrics and analysis inputs.

### 9.8 Experiment tiers

**Gate 1 screening:** three DMC tasks, two shift types, three seeds.

**Gate 2 component selection:** full ablations on the screening suite.

**Gate 3 final DMC:** six tasks, selected schedules, five seeds.

**Gate 4 external validation:** four Meta-World tasks and representative visual subsets.

The expected final workload is approximately 220 to 320 training runs. A benchmark timing run will convert this range into GPU days before the full launch.

## 10. Error Handling and Safety Rules

### False alarms and router oscillation

Use detector hysteresis, a minimum regime dwell time, and switching cooldown. Log every proposed and accepted switch.

### Adapter capacity exhaustion

Use the explicit merge policy described above and record the affected adapter IDs, likelihoods, and memory counts. Capacity events are included in analysis.

### Cross-boundary replay contamination

Reject any batch whose transitions contain multiple detected regimes or a boundary inside the learning window. This is a tested invariant, not a best-effort behavior.

### Non-finite training state

Retain upstream finite checks, add per-module gradient norms, and fail the run with a structured reason after saving the last valid checkpoint and offending batch metadata. Do not silently skip repeated non-finite updates.

### Out-of-memory conditions

The launcher records the failed configuration. Automatic batch-size reduction is permitted only in exploratory runs. Formal comparisons use fixed, pre-declared configurations.

### Resume mismatch

Checkpoint loading validates the full model, detector, router, adapter capacity, and replay schema. Incompatible checkpoints fail with a clear message rather than partially loading.

### Server configuration drift

The launcher runs a preflight check for Python, JAX, CUDA, GPU model, available memory, upstream manifest, and configuration hash before dispatching experiments.

## 11. Testing Strategy

### Unit tests

- synthetic abrupt and gradual residual shifts for detector calibration;
- detector false-alarm behavior on stationary sequences;
- router reuse, allocation, composition, and capacity exhaustion;
- adapter zero-initialization preserving base outputs;
- uncertainty weights are finite, monotonic with cumulative uncertainty, and shape-stable;
- deterministic shift schedules;
- replay memory quotas and boundary invariants;
- configuration validation and hash stability.

### Parity and regression tests

- unchanged copied upstream smoke tests;
- tensor-level parity for derived core code with all SHIFT features disabled;
- short DMC learning-curve regression against the upstream baseline;
- checkpoint interruption-resume equivalence;
- Dependency-free local logic tests and Conda-based JIT GPU smoke tests on the Linux server.

### Integration tests

- abrupt shift causing exactly one logged boundary under an oracle detector;
- recurring schedule reactivating the expected adapter;
- compositional schedule activating the configured top-k adapters;
- replay batch to agent update with all added metadata;
- end-to-end metric collection and figure regeneration from a small fixture.

### Experiment-system tests

- duplicate run prevention by configuration hash;
- failed-run classification and retry policy;
- multi-GPU scheduler allocation;
- immutable raw results and reproducible aggregate tables;
- plot generation without reading undeclared local paths.

## 12. Twenty-Four-Week Roadmap

### Weeks 1-3: baseline and novelty audit

- ingest and hash the upstream snapshot;
- reproduce three DMC tasks;
- conduct full-text review of 15-25 closest papers;
- freeze terminology, claims, and baseline definitions.

### Weeks 4-6: benchmark

- implement deterministic DMC shift wrappers;
- implement abrupt, gradual, and recurring schedules;
- finish metrics and hidden oracle-evaluation stream;
- freeze initial screening configurations.

### Weeks 7-10: detector and theory

- implement multi-channel residual extraction and Page-CUSUM;
- calibrate false alarms and detection delay;
- complete the first formal proposition and proof draft.

### Weeks 11-14: modular adaptation

- implement the adapter bank and router;
- implement boundary-aware replay;
- validate recurring and compositional reuse;
- run core ablations.

### Weeks 15-18: reliable imagination and cross-domain support

- implement prior ensemble and uncertainty weighting;
- integrate Meta-World;
- complete three-seed component screening;
- freeze the final algorithm.

### Weeks 19-24: final evidence and manuscript

- run five-seed primary experiments;
- complete statistics, figures, failure cases, and resource analysis;
- write manuscript and appendix;
- finalize reproducibility and release documentation.

## 13. Stage Gates and Pivot Rules

### Week 3: baseline gate

Proceed only when baseline runs are reproducible and resource measurements are stable. Infrastructure defects take priority over algorithm work.

### Week 6: novelty gate

Proceed only if full-text review confirms that no existing method already combines unlabeled multi-channel diagnosis, compositional adapter reuse, and reliability-controlled Dreamer imagination under the stated benchmark.

If this fails, revise the main claim before further implementation.

### Week 10: detector gate

Target stationary false-alarm control, abrupt-shift AUROC of at least 0.85 on the screening suite, and consistent sensitivity to gradual shifts.

If a single-model detector fails, test a small residual ensemble. If shift-type diagnosis remains unreliable, remove type classification from the main claim rather than reporting unsupported causal interpretation.

### Week 14: core method gate

Target at least 10% average improvement in post-shift return AUC over DreamerV3 on the screening suite and improvement over the nearest implemented baseline.

If discrete routing fails, retain diagnosis and replace it with continuous context modulation. Stop expanding secondary components until the core improvement is established.

### Week 18: contribution gate

Each retained component must independently improve at least one pre-declared dimension: control, detection, forgetting, calibration, or efficiency. Components without independent evidence are removed from the main method and may be reported as negative analysis.

### Week 22: external-validity gate

The intended broad claim requires improvement on at least four of six DMC tasks and three of four Meta-World tasks, with aggregate confidence intervals supporting the main conclusion.

If this is not met, narrow the paper's scope and avoid universal or general claims.

## 14. Publication Strategy

The final journal choice is result-dependent and must be checked against the submission-year JCR category, current scope, recent accepted papers, review time, and open-access requirements.

- If method, theory, and cross-domain results are all strong: consider method-focused venues such as *Neural Networks* or *IEEE Transactions on Neural Networks and Learning Systems*.
- If the method and engineering evidence are strong but theory is limited: consider venues such as *Engineering Applications of Artificial Intelligence* or *Knowledge-Based Systems*.
- Maintain a second submission tier whose current JCR status is verified only when the manuscript is ready.

The paper must not be written around a journal name before the final evidence is known.

## 15. Main Risks

### Novelty collision

Risk: a concurrent paper covers the same combination.

Mitigation: repeat targeted literature checks at the novelty gate and before submission; keep benchmark, diagnosis, composition, and reliability claims separable.

### Detector confounding

Risk: one shift affects multiple residual channels.

Mitigation: report dominant-channel diagnosis rather than claiming perfect causal identification; include mixed labels and confusion analysis.

### Adapter proliferation

Risk: false alarms consume adapter capacity.

Mitigation: hysteresis, minimum dwell time, zero-impact allocation, merge logging, and capacity stress tests.

### Compute overrun

Risk: the full factorial matrix exceeds two to three RTX 4090 GPUs.

Mitigation: gated three-seed screening, freeze the final algorithm before five-seed runs, and avoid running every baseline on every auxiliary setting.

### Weak theory

Risk: assumptions required for a broad performance theorem are unrealistic.

Mitigation: prioritize a correct detector false-alarm/delay proposition and empirical calibration; do not force an invalid convergence theorem.

### Cross-domain failure

Risk: Meta-World results do not support broad generality.

Mitigation: narrow claims to controlled non-stationary continuous control and report the cross-domain result transparently.

## 16. Completion Criteria

The project is ready for manuscript submission only when:

- the upstream snapshot and license provenance are auditable;
- all primary baselines and ablations are complete;
- all primary results use five seeds and the declared statistics;
- raw data regenerate every reported table and figure;
- the main claims match the measured scope;
- failed and negative results are documented;
- tests, lint, type checks, and smoke runs pass in the release environment;
- the manuscript, appendix, data statement, code instructions, and artifact checklist are complete;
- the target journal's current quartile and scope have been reverified.

## 17. Selected Related Work for the Initial Audit

These references establish the initial competition map. They are not a substitute for the Week 1-3 full-text review.

1. Hafner et al., *Mastering Diverse Domains through World Models* / later Nature version, arXiv:2301.04104: <https://arxiv.org/abs/2301.04104>
2. Ying et al., *Task Aware Dreamer for Task Generalization in Reinforcement Learning*, arXiv:2303.05092: <https://arxiv.org/abs/2303.05092>
3. Pan et al., *Continual Visual Reinforcement Learning with A Life-Long World Model*, arXiv:2303.06572: <https://arxiv.org/abs/2303.06572>
4. Prasanna et al., *Dreaming of Many Worlds: Learning Contextual World Models Aids Zero-Shot Generalization*, arXiv:2403.10967: <https://arxiv.org/abs/2403.10967>
5. Zhou et al., *Self-Consistent Model-based Adaptation for Visual Reinforcement Learning*, arXiv:2502.09923: <https://arxiv.org/abs/2502.09923>
6. Lanier et al., *Adapting World Models with Latent-State Dynamics Residuals*, arXiv:2504.02252: <https://arxiv.org/abs/2504.02252>
7. Sun et al., *Knowledge Retention for Continual Model-Based Reinforcement Learning*, arXiv:2503.04256: <https://arxiv.org/abs/2503.04256>
8. Li et al., *Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots*, arXiv:2504.16680: <https://arxiv.org/abs/2504.16680>

## 18. Design Decision Summary

- Use the ambitious SHIFT-Dreamer scope rather than a minimum publishable modification.
- Keep all contributions tied to one open-world shift problem.
- Copy DreamerV3 into `projectA`, while preserving an immutable upstream snapshot and modifying only the derived research implementation.
- Use a fixed-capacity sparse adapter bank because JAX parameters require static shapes.
- Treat the benchmark and diagnostic evidence as first-class contributions.
- Use staged compute gates so large contributions do not prevent completion.
- Select the journal only after final evidence and current JCR status are known.

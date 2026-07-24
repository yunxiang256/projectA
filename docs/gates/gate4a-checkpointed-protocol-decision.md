# Gate 4A Checkpointed Evaluation Protocol

**Result: PROTOCOL_REPAIRED / DETECTOR_GATE_STILL_FAILS.**

The benchmark now supports a two-stage evaluation protocol:

1. pretrain DreamerV3 on a stationary schedule;
2. save a checkpoint before the evaluation shift;
3. load that checkpoint with script=eval_only;
4. run the hidden scheduled shift without world-model updates.

The implementation is in tools/run_checkpointed_detector.py. The existing
run_detector_shift.py now records the eval script and checkpoint path in the
run identity/config. A ckpt/latest pointer is resolved only when its target
is a sibling checkpoint directory.

## Verification

- Smoke protocol: outputs/smoke-checkpointed/
- Smoke pretrain and eval exit codes: 0
- Full tests: 207 passed
- Ruff: clean
- Compileall: clean
- third_party/dreamerv3_upstream: unchanged

## Frozen-model diagnostic

A stationary 5,000-step Cartpole pretrain was evaluated for 10,000 steps under
the existing abrupt mass schedule (step=7000, scale 1.5):

- pretrain: outputs/diagnostic-stationary-pretrain/dreamerv3-shift-benchmark__dmc_cartpole_swingup__s2__987307cbe559
- eval: outputs/diagnostic-checkpointed-eval/
- detector event digest:
  d7ecab6cb0a9732901d511a297b77a589ea778bd9fed46b0565053a56ad952fa

Artifact replay with the frozen detector configuration produced:

| Metric | Result |
| --- | ---: |
| AUROC | 0.4905 |
| False alarms / 10k | 1.4286 |
| Detector boundary | 6019 |
| True step-7000 boundary | missed |
| Detection delay | not applicable |
| Post-extra alarms | 0 |

The protocol removes the known online-training drift confound, but this
checkpoint/model pair still does not make the mass shift identifiable. This is
evidence against claiming that protocol repair alone solved Gate 4A.


## Physics observability check

Using DMC Cartpole with the same seed, initial state, and 200 identical random
actions, the unshifted and mass-1.5 trajectories were identical before step
100 (pre_max=0.0). After mutating body_mass at step 100, the first state
difference was 0.0449, the maximum was 0.3517, and the mean difference over
the final 50 steps was 0.2589. The schedule therefore creates a measurable
physical transition; the detector failure is downstream of environment
observability rather than a no-op mass mutation.

## Decision

Keep the 220--320-run paper matrix blocked. The next controlled experiment is
a longer stationary pretraining sweep plus a physics-observability check across
shift factors/scales. Threshold tuning must remain frozen until that evidence
is available; no oracle labels or shift-time warmup may be used to manufacture
a pass.

## Follow-up residual audit

The first diagnostic used posterior-conditioned reconstruction residuals. The
implementation already emitted prior-conditioned residuals for the shadow
reference, so the main detector was changed to prefer those channels while
retaining a posterior fallback for legacy custom agents. The prior dynamics
channel was also corrected to compare the current posterior RSSM stochastic
state against the action-conditioned prior prediction; it now uses stochastic
feature MSE rather than duplicating posterior KL.

The following checkpointed, intra-episode evaluations were run without oracle
labels, shift-time warmup, or world-model updates:

| Evaluation | Dynamics AUROC | Observation AUROC | Reward AUROC | Result |
| --- | ---: | ---: | ---: | --- |
| mass x3, step 7050, 10k steps, prior residual | 0.362 | 0.201 | 0.518 | fail |
| friction x3, step 2050, 4k steps | 0.551 | 0.541 | 0.497 | fail |
| gravity x1.5, step 2050, 4k steps | 0.536 | 0.575 | 0.496 | fail |
| actuator gain x0.5, step 2050, 4k steps | 0.518 | 0.196 | 0.497 | fail |
| mass x3, step 1050, 3k steps, stochastic MSE | 0.484 | 0.076 | 0.496 | fail |
| mass x3, step 1050, 3k steps, prior decoder prediction MSE | 0.487 | 0.084 | 0.496 | fail |

The physical mutation remains observable in the environment-level trajectory
check, but the frozen DreamerV3 latent residuals are near-random or
systematically lower after the shift. Replacing decoder NLL with prior decoder
mean-squared prediction error also failed to improve separability. This is an identifiability failure of
the current detector/world-model interface, not a CUSUM threshold failure.

## Gate decision

Gate 4A remains **BLOCKED**. Do not launch the 220--320-run paper matrix. The
next research branch must introduce and validate a shift-sensitive transition
representation or an explicitly observable benchmark signal, with a negative
stationary control and a held-out factor. Any detector change must first pass
the independent AUROC/false-alarm/delay gate before router, replay, adapter,
or uncertainty experiments are expanded.



## Transition-probe follow-up (2026-07-24)

The independent oracle-free probe was extended with a deterministic kNN
transition model. It supports two targets: absolute next_state (legacy) and
action-conditioned delta = next_state - state. The delta target is the
research configuration because it reduces false separability caused by policy
state-distribution drift. Thresholds are computed from a held-out stationary
calibration split using a conservative conformal rank; shift labels are read
only by the evaluator.

For each held-out factor, the probe was fit on steps 0--899 and calibrated on
steps 900--999 of the same trajectory. With k=3, persistence=3, and quantile
0.999, the short 3,000-step artifacts produced:

| Factor | AUROC | False alarms / 10k | Delay | Result |
| --- | ---: | ---: | ---: | --- |
| mass x3 | 0.9261 | 0.0 | 319 | provisional pass |
| gravity x1.5 | 0.9581 | 0.0 | 382 | provisional pass |
| actuator gain x0.5 | 0.9188 | 0.0 | 334 | provisional pass |
| friction x3 | 0.9536 | 0.0 | 350 | provisional pass |

This is a same-trajectory diagnostic, not a final detector gate. Three
independent 3,000-step stationary seeds exposed long-horizon false alarms
(approximately 53--934 per 10k for the static split calibration, depending on
seed and k). Therefore the probe is NOT yet approved for Dreamer integration.
The remaining blocker is long-horizon, cross-seed calibration under
policy-induced state drift. The paper matrix remains blocked until an online
reference-set/conformal-CUSUM design passes the same AUROC, false-alarm, and
delay criteria on held-out stationary seeds.



## Online conformal-CUSUM follow-up (2026-07-24)

The online reference-set and conformal-CUSUM implementation was evaluated
with the corrected streaming protocol: records at or before the last
calibration step are excluded from online alarms. This removed calibration
interval artifacts, but the independent stationary controls still failed the
hard gate.

Using k=3, delta target, drift=1, threshold=50, persistence=1:

| Evaluation | AUROC | False alarms / 10k | Delay | Result |
| --- | ---: | ---: | ---: | --- |
| mass x3 | 0.7289 | 0.0 on shift pre-window | 182 | fail AUROC |
| gravity x1.5 | 0.9573 | 0.0 on shift pre-window | 263 | fail stationary controls |
| actuator gain x0.5 | 0.8193 | 0.0 on shift pre-window | 357 | fail AUROC |
| friction x3 | 0.9143 | 0.0 on shift pre-window | 360 | fail stationary controls |
| stationary seed 0 | -- | 305.5 | -- | fail |
| stationary seed 1 | -- | 70.1 | -- | fail |
| stationary seed 2 | -- | 125.2 | -- | fail |

The online reference updates reduce some policy drift but also absorb
shift-sensitive transitions, lowering mass and actuator-gain AUROC. The
conformal-CUSUM component is therefore retained as a measured baseline and
not connected to Dreamer. The next branch must use a more shift-specific
representation (for example acceleration/force channels or a learned
action-conditioned latent transition with a frozen reference) and repeat the
same independent stationary protocol.

## Physical representation matrix follow-up (2026-07-24)

The public trajectory probe was extended with four fixed representations:
`delta`, `position_delta`, `velocity_delta` (Cartpole velocity dimension = 2),
and reset-safe `second_difference`. The matrix used the existing four abrupt
shift artifacts and three independent stationary seed artifacts, with the same
calibration quantile, kNN size, persistence, and hard-gate limits for every
representation. Reports and SHA-256 hashes are in
`outputs/physical_representation_gate/matrix.json`.

| Representation | All four shifts | All three stationary controls | Gate |
| --- | --- | --- | --- |
| delta | pass | fail, 53--807 false alarms / 10k | blocked |
| position_delta | pass | fail, 10--794 false alarms / 10k | blocked |
| velocity_delta | fail (gravity FAR 9.52/10k; friction AUROC 0.835) | fail, 16--70 false alarms / 10k | blocked |
| second_difference | fail (AUROC 0.516--0.646 or delay > 500) | pass | blocked |

No representation passes both the held-out shift and stationary-control gates.
This result confirms that the public proprioception signal is physically
observable but that a fixed local kNN residual is not sufficiently stable
under policy and episode-state drift. The physical evaluator is retained as a
control and must not be promoted into Dreamer.

## Promotion decision

The Representation Gate remains **BLOCKED**. The next independent branch may
implement the frozen latent-transition artifact and pilot evaluator, but must
use the same stationary-control protocol. Router, adapter, replay, uncertainty
ablation, Gate 1, and the 220--320-run matrix remain blocked until either the
physical or latent representation passes all controls.

## Latent representation pilot status (2026-07-24)

The independent latent-transition loader and evaluator are implemented and
tested. The evaluator accepts only frozen records containing posterior feature,
action, prior-next feature, and observed posterior-next feature; optional
reward and continuation residuals are included only when present in every
split. It applies the same calibration, AUROC, false-alarm, delay, and
stationary-control thresholds as the physical Gate.

The current Dreamer residual path emits scalar residual summaries only
(`residual/prior_dynamics`, `residual/prior_observation`, and
`residual/prior_reward`). It does not persist the posterior/prior latent
vectors required by the artifact contract. Existing `scores.jsonl` files
therefore cannot be converted into a valid latent artifact without inventing
information. No latent Gate result is claimed, and no synthetic pilot is used
as evidence for the paper.

At the time of this earlier entry, the latent branch remained **DATA-BLOCKED** pending an optional frozen-checkpoint
export path that records the required vectors without changing the upstream
snapshot or consuming oracle schedule metadata.

## Distributional latent V3 pilot (2026-07-24)

The V3 exporter now preserves RSSM deterministic states and next-step prior and
posterior logits, while retaining the V1 artifact path unchanged. A 300-step
eval-only Cartpole smoke used GPU 2 and a frozen stationary checkpoint. The
categorical JS channel reached AUROC 0.9640 and the deterministic channel
reached AUROC 0.9198, confirming that the lost distributional information was
the main source of the earlier weak per-channel signal. The aggregate score
reached AUROC 0.7546 with a 3-step detection delay.

The independent stationary control produced 401.34 false alarms per 10,000
transitions (the held-out run produced 100.0 per 10,000), so the hard latent
gate still fails. The frozen reference bank and short calibration split are
not robust to policy-induced state drift. This is a valid negative result; no
large-scale training or Gate 1 launch is authorized by it.

## Latent exporter smoke and held-out pilot (2026-07-24)

The frozen checkpoint latent exporter is now connected without modifying
`third_party/dreamerv3_upstream`. A 300-step Cartpole eval-only run using
checkpoint `outputs/diagnostic-stationary-pretrain/dreamerv3-shift-benchmark__dmc_cartpole_swingup__s2__987307cbe559/ckpt/20260723T151924F612996`
produced 299 records with 16-dimensional posterior/prior features and a
1-dimensional action. The artifact contains only the contract fields and
strictly increasing steps; no oracle or schedule metadata is emitted.

For an evaluator smoke test, a stationary artifact was split into 100 train
and 100 calibration records, and the abrupt mass-shift artifact was held out
for 299 evaluation records (shift step 100). The report is
`outputs/latent-eval-inputs-20260724/report.json`:

| Metric | Result |
| --- | ---: |
| AUROC | 0.6884 |
| False alarms / 10k | 0.0 |
| First detection delay | missing |
| Scalar residuals included | no |
| Latent Gate | **fail** |

This is a valid exporter/evaluator integration result, not a paper result.
The latent branch is no longer data-blocked, but it remains **Gate-blocked**:
the current frozen representation fails the AUROC and detection requirements.
Do not launch router, adapter, replay, uncertainty, Gate 1, or the
220--320-run matrix. The next latent branch must improve transition
identifiability and repeat the independent stationary-control protocol.

### Scalar residual follow-up (2026-07-24)

The exporter was extended to persist the already available frozen
`residual/prior_reward` as an optional `reward_error` field. The continuation
head was not used: its checkpoint input shape was incompatible with the 16-D
latent feature (`(1, 8)` versus `(16, 8)`), and forcing initialization would
violate eval-only checkpoint semantics.

Using fresh 300-step stationary and mass-shift artifacts with the same train /
calibration / held-out split, the reward-augmented report
`outputs/latent-eval-reward-20260724/report.json` measured AUROC `0.6542`,
false alarms `0.0 / 10k`, and no detected boundary. The evaluator included
`reward_error` and returned `passes_latent_gate=false`. The scalar channel
therefore does not rescue identifiability; the latent branch remains blocked.

## PhysicsAnchor representation pilot v3 (2026-07-24)

The three-seed PhysicsAnchor pilot completed successfully after fixing a
runner-only output-directory bug. A second protocol audit found that the
Dreamer artifact `step` field is a global checkpoint counter (seed 0 starts at
4235), while `ShiftedEnv` schedules the mutation at evaluation-local step 300.
The evaluator was corrected to use evaluation order for shift labels and to
retain artifact steps only for boundary reporting. The original uncorrected
`report.json` is therefore not used as evidence; the corrected report is
`outputs/physics-anchor-representation-pilot-v3-retry-20260724/report.corrected.json`.

| Seed | Aggregate shift AUROC | Physics AUROC | Shift FAR / 10k | Delay | Stationary FAR / 10k | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.8977 | 0.9508 | 733.3 | 6 | 2432.4 | fail |
| 1 | 0.7318 | 0.8738 | 233.3 | 54 | 400.4 | fail |
| 2 | 0.7903 | 0.8936 | 1233.3 | 0 | 2602.6 | fail |

The physical anchor is therefore observable but not stable enough for an
oracle-free detector: the aggregate detector misses the AUROC target on two
seeds and every independent stationary control violates the hard false-alarm
limit of 1 per 10,000 transitions. The Representation Gate remains
**BLOCKED**. Do not launch router, replay, adapter, uncertainty, Gate 1, or the
220--320-run matrix. The next branch must address cross-seed calibration and
policy-induced drift (for example, a frozen action-conditioned transition
representation with an online reference protocol) and repeat the same three
stationary controls.

## Cross-seed pooled frozen reference (2026-07-25)

A strict leave-one-seed-out evaluator pooled 100 stationary train and 100
stationary calibration records from each of the two non-held-out seeds. The
reference and threshold were frozen for the held-out stationary and mass x3
streams. No GPU training or oracle metadata was used. The auditable report is
`outputs/physics-anchor-representation-pilot-v3-retry-20260724/report.loso-pooled.json`
(SHA-256 `6ceaf6931b278d84d759fac0b9b6d5670a72cdcd15acbc6d464876593551e020`).

| Held-out seed | Aggregate AUROC | Physics AUROC | Shift FAR / 10k | Delay | Stationary FAR / 10k |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5909 | 0.9627 | 2366.7 | 0 | 2562.6 |
| 1 | 0.4662 | 0.7378 | 5000.0 | 1 | 4995.0 |
| 2 | 0.4853 | 0.8914 | 5000.0 | 1 | 4995.0 |

The LOSO gate is **BLOCKED**. Independent Dreamer checkpoints do not share an
aligned RSSM coordinate system, so raw latent pooling increases stationary
mismatch rather than solving it. PhysicsAnchor is more invariant but remains
insufficient on seed 1 and fails all stationary controls. Raw cross-seed latent
pooling is closed; the next branch must use a seed-invariant representation.
Gate 1 and the 220--320-run matrix remain blocked.

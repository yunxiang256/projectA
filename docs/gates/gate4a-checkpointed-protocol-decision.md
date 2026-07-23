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

## Decision

Keep the 220--320-run paper matrix blocked. The next controlled experiment is
a longer stationary pretraining sweep plus a physics-observability check across
shift factors/scales. Threshold tuning must remain frozen until that evidence
is available; no oracle labels or shift-time warmup may be used to manufacture
a pass.

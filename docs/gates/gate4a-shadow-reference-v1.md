# Gate 4A: Shadow-Reference Detector v1

## Decision

**PASS for the preregistered independent holdout criterion, with scope warning.** The frozen detector configuration selected on calibration only satisfies every declared holdout threshold on two independent Cartpole Swingup runs. This is detector evidence, not a claim that all DMC tasks or shift schedules are solved.

The calibration trace itself contains one early false alarm and a delayed post-shift alarm. Because calibration is used only for ranking and the independent holdouts pass, the gate is recorded as a scoped pass; the calibration instability is retained as a required follow-up before broad production claims.

## Protocol

- Upstream snapshot: `third_party/dreamerv3_upstream`; manifest verification returned no errors.
- Environment: `shift-dreamer`, Python 3.11, CUDA platform, three NVIDIA RTX 4090 devices.
- Calibration: `dmc_cartpole_swingup`, seed 0, 50,000 steps, abrupt mass x1.5 at step 25,000.
- Holdouts: same task and shift, seeds 1 and 2, 10,000 steps, abrupt mass x1.5 at step 7,000.
- Ranking: 48 two-sided detector candidates ranked on calibration only; top-1 was frozen for holdout evaluation.
- Shadow reference: enabled; sync interval 1,000; freeze probability 0.25; rebaseline dwell 1,000; epsilon 1e-6.

## Frozen Configuration

```json
{
  "cooldown": 5000,
  "drift": 0.5,
  "hysteresis": 0.5,
  "min_dwell": 1000,
  "min_zscore": 1.0,
  "persistence": 1,
  "threshold": 8.0,
  "two_sided": true,
  "warmup_steps": 7000
}
```

Ranking source is calibration only. The validation report records `ranking_source: calibration` for every selected candidate.

## Holdout Evidence

| Case | Events | Boundary | AUROC | False alarms / 10k | Delay | Missing | Extra alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| cartpole_shadow_seed1_shift7000 | 9990 | [7002] | 1.000 | 0.000 | 2 | False | 0 |
| cartpole_shadow_seed2_shift7000 | 9990 | [7003] | 1.000 | 0.000 | 3 | False | 0 |

Aggregate holdout AUROC is `1.000`, mean delay is `2.50` steps, and median delay is `2.50` steps. There are zero missing boundaries, zero pre-shift false alarms, and zero repeated post-shift alarms across the two holdouts.

Declared thresholds: AUROC >= 0.85; false alarms <= 1 per 10,000 pre-shift transitions; no missed shift; median delay <= 500 steps; at most 1 repeated post-shift alarm per shift. All holdout values satisfy these thresholds.

## Calibration Diagnostic

The calibration case selected the frozen configuration with AUROC `0.500`, one pre-shift false alarm (`[7002, 38931]`), and first detection delay `13931` steps. This is a scope/risk warning: the detector must be rechecked on Walker, Cheetah, gradual, recurring, and additional seeds before using it as a universal Gate 1 detector.

## Provenance

- Input manifest: `outputs/shadow-detector-v1/shadow-detector-v1-manifest.json` (SHA256 `3090c04b7ea7606c68f9dca4acc4979e54b2eaf77d24cd60f7eb4c78f35c7668`).
- Calibration/holdout report: `outputs/shadow-detector-v1/shadow-detector-v1-report.json` (SHA256 `55a56d593b4a2e1be1ce8f89da170a9ae212adb2ab01e22194befd02ceef93e5`).
- Run identities and event SHA256 values are recorded in `gate4a-shadow-reference-v1-manifest.json`.
- Upstream immutable snapshot remained unchanged; `verify_manifest()` returned `[]`.

## Next Decision

Do not treat this scoped Cartpole result as final detector validation. Before publication-scale claims, run the same frozen configuration on the remaining DMC tasks and all three schedule families. Gate 1 production may be used as a screening matrix only if its reports retain this detector scope and do not silently promote the calibration result to a universal claim.

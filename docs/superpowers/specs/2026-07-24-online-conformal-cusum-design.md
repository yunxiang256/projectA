# Online Reference-Set Conformal-CUSUM Design

## Objective

Reduce long-horizon false alarms from the kNN delta transition probe under
policy-induced state drift, while preserving detection of abrupt physical
shifts. The component must remain oracle-free and independently evaluable
before any Dreamer integration.

## Components

OnlineConformalCUSUM consumes a fitted KNNTransitionProbe and a stationary
calibration split. For every public transition it emits:

- kNN delta residual score;
- conservative empirical conformal p-value;
- Page-CUSUM statistic;
- boundary flag and reference-update flag.

The p-value is computed as (1 + count(calibration_score >= score)) / (n + 1).
Evidence is max(0, -log(p) - drift). The CUSUM resets only after a declared
boundary or an explicit reset. A boundary requires the CUSUM to cross the
configured threshold; persistence and cooldown prevent duplicate alarms.

The probe reference set is updated only when p-value is at least
reference_update_pvalue, the CUSUM is zero, and the detector is outside its
cooldown. Shift-suspicious transitions therefore cannot be learned into the
reference set. Reference updates use a bounded FIFO capacity and retain the
initial robust feature and residual scales.

## Evaluation Protocol

The evaluator fits the probe on an initial stationary prefix, calibrates p-values
on a held-out stationary split, and streams the remaining records through the
online detector. It reports AUROC from raw scores, false alarms per 10,000
transitions, first detection delay, post-shift extra alarms, and hard-gate status.
Stationary controls use the same streaming protocol with no shift step.

The gate remains strict: AUROC >= 0.85, false alarms <= 1 per 10,000, delay <=
500, and no missing boundary. No oracle metadata is read by the detector.

## Failure policy

If stationary controls fail, the detector is not connected to Dreamer, and the
220--320 experiment matrix remains blocked. Any later detector change must pass
the same independent artifact protocol.

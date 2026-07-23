# Gate 4A Detector Root-Cause Analysis

The holdout failure is attributable to weak and nonstationary residual signal,
not only to the Page-CUSUM threshold.

## Evidence

For the independent seed-1 10k trace (shift at step 7,000), raw residual
AUROC over the one-thousand-step pre/post windows is:

| Channel | Raw AUROC | Pre mean | Post mean |
| --- | ---: | ---: | ---: |
| dynamics | 0.565 | 0.0269 | 0.0294 |
| observation | 0.482 | 0.4527 | 0.4419 |
| reward | 0.231 | 1.5006 | 1.4587 |

Reward changes in the negative direction, while the current detector only
accumulates positive residual excursions. Dynamics changes by roughly 0.0025
in the mean after online learning has adapted, so a detector cannot recover a
0.85 classifier AUROC from that channel alone.

A signed two-sided residual prototype detects the 10k shift at steps 7,007--
7,010 for both seeds, but on the 50k pilot it emits four pre-shift alarms and
five post-shift repeats. Requiring two channels to corroborate removes some
training drift but misses seed 1 because the dynamics signal is too weak.

A linear search over signed combinations of the three raw residual channels
reaches AUROC 0.771 on seed 1, still below the 0.85 target. This is an
upper-bound diagnostic on the existing event stream, not a trained detector.

## Architectural implication

The online world model is adapting quickly enough to erase the mass-shift
signature. A publishable detector needs an independent reference, such as a
frozen or slowly updated shadow world model captured before each regime, and
two-sided signed likelihood features. The control world model can continue
learning; the shadow reference must not be updated by post-change samples
until a boundary is confirmed.

This design must be evaluated against the same calibration/holdout protocol.
No Gate 1 production matrix should start until a shadow-reference prototype
has an independent-seed AUROC of at least 0.85 with bounded false alarms and
repeat alarms. Increasing shift severity or changing labels solely to make
the detector pass is not an acceptable substitute for the reference model.

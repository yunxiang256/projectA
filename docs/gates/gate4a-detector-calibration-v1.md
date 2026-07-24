# Gate 4A Detector Calibration v1

Status: **NOT READY FOR GATE 1 PRODUCTION**

## Protocol

The detector was calibrated only on the 50,000-step Cartpole Swingup trainable
adapter pilot (seed 0, abrupt mass shift at step 25,000). The holdout split
contains two oracle-free online detector traces with the shift at step 7,000:
seed 0 and an independent seed 1. Shift steps are present only in
gate4a-detector-calibration-v1-manifest.json; detector event logs contain no
oracle labels.

The candidate grid contains 48 configurations spanning warmup, threshold,
drift, minimum z-score, persistence, and the hardened cooldown/dwell settings.
The calibration report is outputs/detector-calibration-v1.json. Its manifest
and event-log digests provide the reproducibility record.

## Calibration results

| Rank | warmup | threshold | drift | min_zscore | persistence | pre false | post extra | delay | AUROC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7000 | 8 | 1.0 | 2 | 5 | 0 | 0 | 14998 | 0.377 |
| 2 | 7000 | 16 | 1.0 | 2 | 5 | 0 | 0 | 15258 | 0.375 |
| 3 | 7000 | 16 | 1.0 | 1 | 5 | 0 | 1 | 3341 | 0.375 |

The calibration split therefore has no configuration that is simultaneously
fast, repeat-free, and high-AUROC.

## Holdout results

The three calibration-selected configurations were evaluated without
re-ranking on both holdout seeds.

| Config rank | Holdout seed | pre false | post extra | delay | missing | AUROC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 41 | no | 0.762 |
| 1 | 1 | 0 | 0 | missing | yes | 0.526 |
| 2 | 0 | 0 | 0 | missing | yes | 0.783 |
| 2 | 1 | 0 | 0 | missing | yes | 0.526 |
| 3 | 0 | 0 | 0 | 48 | no | 0.796 |
| 3 | 1 | 0 | 0 | missing | yes | 0.526 |

As a diagnostic, ranking all 48 candidates directly on the seed-1 holdout
(the result is not used as a claim of generalization) found a best case of
warmup 7000, threshold 8, drift 0.5, min_zscore 1, persistence 1: zero false
alarms, zero repeats, 595-step delay, and AUROC 0.549. Thus the AUROC target
of 0.85 is not reachable by the tested threshold grid on the independent seed.

## Gate decision

Gate 4A plumbing remains valid, but detector accuracy is **not established**.
Do not start the 36-case Gate 1 production matrix or the 220--320-run paper
matrix yet. The next implementation must address the observed conflict between
online world-model learning drift and fixed-reference CUSUM calibration, then
repeat this split protocol with a pre-registered detector design and an
independent seed/time holdout.

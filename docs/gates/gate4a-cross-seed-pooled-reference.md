# Gate 4A Cross-Seed Pooled Frozen Reference

Decision: **BLOCKED**

## Scope

- Input: existing PhysicsAnchor three-seed artifacts
- Held-out protocol: leave one seed out (LOSO)
- Reference bank: 100 train records from each of the other two seeds
- Calibration bank: 100 calibration records from each of the other two seeds
- Evaluation: held-out stationary control and abrupt mass x3 stream
- Shift label: evaluation-local transition index 300
- Online reference updates: disabled
- New GPU training: none
- Machine report: `outputs/physics-anchor-representation-pilot-v3-retry-20260724/report.loso-pooled.json`
- Report SHA-256: `6ceaf6931b278d84d759fac0b9b6d5670a72cdcd15acbc6d464876593551e020`

All train/calibration membership is recorded by seed and artifact hash. The
held-out seed is excluded from both frozen banks. The evaluator receives no
oracle, schedule, regime, factor, or label fields.

## Results

| Held-out seed | Aggregate AUROC | Physics AUROC | Shift FAR / 10k | Delay | Stationary FAR / 10k | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.5909 | 0.9627 | 2366.7 | 0 | 2562.6 | fail |
| 1 | 0.4662 | 0.7378 | 5000.0 | 1 | 4995.0 | fail |
| 2 | 0.4853 | 0.8914 | 5000.0 | 1 | 4995.0 | fail |

The hard gate requires aggregate AUROC >= 0.85, false alarms <= 1 per
10,000 transitions, delay <= 500, and every stationary control passing. No
held-out seed satisfies the gate.

## Interpretation

Pooling raw RSSM states across independently trained seeds is invalid because
the latent coordinate systems are not aligned. The resulting reference bank
produces severe stationary mismatch and near-random aggregate shift ranking.
The scalar PhysicsAnchor channel is more seed-invariant, but it is not
sufficient: seed 1 reaches only 0.7378 AUROC and every stationary control has
hundreds to thousands of false alarms.

Raw cross-seed latent pooling is closed as a promotion route. Do not tune the
threshold or add online updates to rescue this report. The next representation
branch must operate in a seed-invariant space, such as normalized physical
prediction innovations or contrastive transition statistics, and must repeat
the same three held-out stationary controls before Gate 1 is considered.

# Gate 1 Production Pilot

This pilot uses the same Cartpole Swingup abrupt mass-shift case as the smoke
validation, but increases the budget to 50,000 environment steps. It is kept in
a separate manifest and output root so the 500-step smoke evidence remains
immutable.

| Method | Seed | Exit | Checkpoints | Train FPS | Pre-shift mean score | Post-shift mean score | Post-shift tail-5 mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DreamerV3 shift baseline | 0 | 0 | 1 | ~670-680 | 27.00 (24 episodes) | 18.27 (25 episodes) | 20.89 |
| SHIFT-Dreamer trainable adapter | 0 | 0 | 1 | ~550-570 | 25.78 (24 episodes) | 16.77 (25 episodes) | 20.32 |

The abrupt shift is scheduled at step 25,000. Both runs completed at the
50,000-step budget, wrote metrics and scores, and produced a checkpoint. This
pilot has one task, one shift factor, one schedule, and one seed; it is a
runtime and measurement check, not evidence of superiority. The post-shift
scores are noisy and do not justify expanding or pruning the method without
the planned multi-seed screening.

## Detector Diagnostic

The SHIFT-Dreamer event log contains 49,950 per-step detector events. With the
default detector configuration, it emitted 207 boundaries: 104 before the
known shift at step 25,000 and 103 after it. The first post-shift boundary was
step 25,168 (168-step delay), followed by repeated alarms roughly every few
hundred steps. This is a high false-alarm burden for a single abrupt shift and
must be addressed through detector re-baselining or calibration before the
full production matrix is launched.

Manifest: `docs/gates/gate-01-production-pilot-manifest.json`

Run commands:

```bash
cd /workspace/projectA
export PATH=/root/miniconda3/envs/shift-dreamer/bin:$PATH
PYTHONPATH=. python tools/run_gate1_screening.py --steps 50000 \
  --output-root outputs/gate1-production-pilot \
  --manifest docs/gates/gate-01-production-pilot-manifest.json --index 0
PYTHONPATH=. python tools/run_gate1_screening.py --steps 50000 \
  --output-root outputs/gate1-production-pilot \
  --manifest docs/gates/gate-01-production-pilot-manifest.json --index 6
```

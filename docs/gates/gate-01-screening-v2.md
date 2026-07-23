# Gate 1 Screening v2

The detector defaults now include a longer learning warmup and persistent
alarm evidence so model-learning residual drift is less likely to be treated
as an environment shift:

```text
warmup_steps=5000
threshold=8.0
drift=0.5
min_dwell=1000
cooldown=5000
min_zscore=2.0
persistence=3
```

The first v2 smoke case is SHIFT-Dreamer on Cartpole Swingup, abrupt mass
shift, seed 0, at 500 steps. It exited with code `0`, produced one checkpoint,
and wrote 499 detector events. Its config digest is `2da8dae5a01c`.

Manifest: `docs/gates/gate-01-screening-v2-manifest.json`

The original 500-step manifest remains historical evidence for the previous
detector configuration. The launcher now preserves completed results only
when the stored `config_digest` matches the current case, preventing stale
checkpoints from being reported as current experiments.

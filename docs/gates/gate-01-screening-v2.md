# Gate 1 Screening v2

**Result: PASS for 36-case execution and artifact integrity.**

This gate validates reproducible launcher behavior across the preregistered screening matrix. It is not a control-performance claim: each run is only 500 environment steps and no statistical comparison or publication result is inferred.

## Matrix

- Cases: `36`; completed: `36`; nonzero exits: `0`; missing checkpoints: `0`.
- Methods: `{'dreamerv3-shift-benchmark': 18, 'shift-dreamer-trainable-adapter': 18}`.
- Tasks: `{'dmc_cartpole_swingup': 12, 'dmc_cheetah_run': 12, 'dmc_walker_walk': 12}`.
- Schedules: `{'abrupt': 18, 'gradual': 18}`.
- Shift factor: mass, scale 1.5; abrupt and gradual schedules; seeds 0, 1, 2.

## Evidence

| Task | Method | Schedule | Seed | Digest | Final score | Policy FPS | Status |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| dmc_cartpole_swingup | dreamerv3-shift-benchmark | abrupt | 0 | `d7e12761b5db` |  |  | PASS |
| dmc_cartpole_swingup | dreamerv3-shift-benchmark | abrupt | 1 | `69bf711d7aff` |  |  | PASS |
| dmc_cartpole_swingup | dreamerv3-shift-benchmark | abrupt | 2 | `1e7537c9b474` |  |  | PASS |
| dmc_cartpole_swingup | dreamerv3-shift-benchmark | gradual | 0 | `2e996b0a9b3c` |  |  | PASS |
| dmc_cartpole_swingup | dreamerv3-shift-benchmark | gradual | 1 | `70e453401b59` |  |  | PASS |
| dmc_cartpole_swingup | dreamerv3-shift-benchmark | gradual | 2 | `3eda89a0bf7e` |  |  | PASS |
| dmc_cartpole_swingup | shift-dreamer-trainable-adapter | abrupt | 0 | `07eaf2b9d36e` |  | 46.869 | PASS |
| dmc_cartpole_swingup | shift-dreamer-trainable-adapter | abrupt | 1 | `59b8ec857598` |  | 47.946 | PASS |
| dmc_cartpole_swingup | shift-dreamer-trainable-adapter | abrupt | 2 | `8e42a6b29bdf` |  | 47.558 | PASS |
| dmc_cartpole_swingup | shift-dreamer-trainable-adapter | gradual | 0 | `803dc71721ae` |  | 47.197 | PASS |
| dmc_cartpole_swingup | shift-dreamer-trainable-adapter | gradual | 1 | `9b32f01a7662` |  | 47.962 | PASS |
| dmc_cartpole_swingup | shift-dreamer-trainable-adapter | gradual | 2 | `67aee0269212` |  | 48.158 | PASS |
| dmc_walker_walk | dreamerv3-shift-benchmark | abrupt | 0 | `710bb4747e6d` |  |  | PASS |
| dmc_walker_walk | dreamerv3-shift-benchmark | abrupt | 1 | `cd93669c4c75` |  |  | PASS |
| dmc_walker_walk | dreamerv3-shift-benchmark | abrupt | 2 | `f65bfc793fca` |  |  | PASS |
| dmc_walker_walk | dreamerv3-shift-benchmark | gradual | 0 | `186e1d429f7e` |  |  | PASS |
| dmc_walker_walk | dreamerv3-shift-benchmark | gradual | 1 | `391625f75823` |  |  | PASS |
| dmc_walker_walk | dreamerv3-shift-benchmark | gradual | 2 | `9373e8b9eb13` |  |  | PASS |
| dmc_walker_walk | shift-dreamer-trainable-adapter | abrupt | 0 | `387a14cf8f8e` |  | 45.481 | PASS |
| dmc_walker_walk | shift-dreamer-trainable-adapter | abrupt | 1 | `e963be49703f` |  | 43.400 | PASS |
| dmc_walker_walk | shift-dreamer-trainable-adapter | abrupt | 2 | `32b4fb9b9469` |  | 44.525 | PASS |
| dmc_walker_walk | shift-dreamer-trainable-adapter | gradual | 0 | `3cd9ca9025be` |  | 45.790 | PASS |
| dmc_walker_walk | shift-dreamer-trainable-adapter | gradual | 1 | `9ed91aef66c5` |  | 45.602 | PASS |
| dmc_walker_walk | shift-dreamer-trainable-adapter | gradual | 2 | `987194398288` |  | 45.996 | PASS |
| dmc_cheetah_run | dreamerv3-shift-benchmark | abrupt | 0 | `a79f95c63f51` |  |  | PASS |
| dmc_cheetah_run | dreamerv3-shift-benchmark | abrupt | 1 | `e8453b0a1a52` |  |  | PASS |
| dmc_cheetah_run | dreamerv3-shift-benchmark | abrupt | 2 | `695cebff5098` |  |  | PASS |
| dmc_cheetah_run | dreamerv3-shift-benchmark | gradual | 0 | `c36168e80cd9` |  |  | PASS |
| dmc_cheetah_run | dreamerv3-shift-benchmark | gradual | 1 | `054eca87a0aa` |  |  | PASS |
| dmc_cheetah_run | dreamerv3-shift-benchmark | gradual | 2 | `de2ed5dddfc2` |  |  | PASS |
| dmc_cheetah_run | shift-dreamer-trainable-adapter | abrupt | 0 | `0b15287e047c` |  | 48.152 | PASS |
| dmc_cheetah_run | shift-dreamer-trainable-adapter | abrupt | 1 | `b073624c2c3c` |  | 48.921 | PASS |
| dmc_cheetah_run | shift-dreamer-trainable-adapter | abrupt | 2 | `90dc39370eac` |  | 47.779 | PASS |
| dmc_cheetah_run | shift-dreamer-trainable-adapter | gradual | 0 | `bb492e2b9cef` |  | 47.081 | PASS |
| dmc_cheetah_run | shift-dreamer-trainable-adapter | gradual | 1 | `3e500fb9c3f2` |  | 46.578 | PASS |
| dmc_cheetah_run | shift-dreamer-trainable-adapter | gradual | 2 | `b4e2f8ed343a` |  | 49.130 | PASS |

## Provenance

- Manifest: `docs/gates/gate-01-screening-v2-manifest.json`; every case has `returncode=0`, a run identity, and a checkpoint under `ckpt/`.
- Immutable upstream verification remained clean before runs.
- Generated outputs remain under ignored `outputs/gate1-v2/`.

## Next Decision

Use this matrix to select longer runs and predeclare analyses. Do not expand to the 220–320 training campaign until the 500-step screening results and the scoped shadow-detector Gate 4A warning are reviewed; the detector evidence currently covers only Cartpole abrupt mass holdouts.

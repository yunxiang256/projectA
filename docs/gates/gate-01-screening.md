# Gate 1: DMC Screening Matrix

The screening matrix contains 36 identity-stable cases:

- 3 tasks: Cartpole Swingup, Walker Walk, and Cheetah Run;
- 2 methods: DreamerV3 shift baseline and SHIFT-Dreamer trainable adapters;
- 2 schedules: abrupt and gradual mass shift at scale 1.5;
- 3 seeds: 0, 1, and 2;
- smoke budget: 500 environment steps per case.

| Task | Schedule | Seed | DreamerV3 | SHIFT-Dreamer | Baseline train FPS | SHIFT train FPS | Status |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| dmc_cartpole_swingup | abrupt mass | 0 | `outputs/gate1/baseline/dreamerv3-shift-benchmark__dmc_cartpole_swingup__s0__d7e12761b5db` | `outputs/gate1/shift/shift-dreamer-trainable-adapter__dmc_cartpole_swingup__s0__e081695e1fc8` | 380.15 | 275.28 | PASS |

Both completed runs exited with code `0` and contain checkpoints. At 500 steps, the score stream is empty because the smoke budget is intended to validate execution and artifact contracts; it is not a performance comparison. The full matrix should use the configured production budget before any scientific conclusion.

Manifest: `docs/gates/gate-01-screening-manifest.json`

Gate 1 status: MATRIX READY; 2/36 cases executed.

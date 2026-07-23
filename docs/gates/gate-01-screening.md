# Gate 1: DMC Screening Matrix

The screening matrix contains 36 identity-stable cases:

- 3 tasks: Cartpole Swingup, Walker Walk, and Cheetah Run;
- 2 methods: DreamerV3 shift baseline and SHIFT-Dreamer trainable adapters;
- 2 schedules: abrupt and gradual mass shift at scale 1.5;
- 3 seeds: 0, 1, and 2;
- smoke budget: 500 environment steps per case.

| Result | Count |
| --- | ---: |
| Completed with exit code `0` and checkpoint | 36 |
| Failed or incomplete | 0 |

All 36 cases exited with code `0` and contain checkpoints. The manifest records each identity-stable output directory and configuration digest. At 500 steps, the score stream is empty because the smoke budget is intended to validate execution and artifact contracts; it is not a performance comparison. The full matrix should use the configured production budget before any scientific conclusion.

To resume one case on the server:

```bash
cd /workspace/projectA
export PATH=/root/miniconda3/envs/shift-dreamer/bin:$PATH
PYTHONPATH=. python tools/run_gate1_screening.py --steps 500 --index <index>
```

To launch the full matrix sequentially:

```bash
PYTHONPATH=. python tools/run_gate1_screening.py --steps <production_steps> --all
```

Manifest: `docs/gates/gate-01-screening-manifest.json`

Gate 1 status: SMOKE MATRIX COMPLETE; 36/36 cases executed successfully. Production-budget screening is still pending.

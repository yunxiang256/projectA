# Gate 4A: Online DreamerV3 Residual Plumbing

| Task | Seed | Schedule | residual_count | finite_rate | Oracle boundaries | Detector boundaries | False alarms | Missing boundaries | Detection delays | Policy FPS | Status |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| dmc_cartpole_swingup | 0 | abrupt-mass-7000-1.5 | 9990 | 1.000000 | 1 | 1 | 1 | 1 | [] | 77.53546791713484 | PASS |

Gate 4A plumbing result: PASS; detector accuracy: NOT ESTABLISHED

This gate verifies online residual plumbing and artifact integrity. Detection accuracy requires frozen, adequately trained checkpoint calibration and is not claimed by this smoke gate.

For this 10,000-step run, the detector boundary occurred at step 5,703,
before the oracle shift at step 7,000. The resulting accuracy summary is one
false alarm, one missing oracle boundary, and no valid detection delay. This
run must not be used as evidence that the detector meets the AUROC or false
alarm targets.

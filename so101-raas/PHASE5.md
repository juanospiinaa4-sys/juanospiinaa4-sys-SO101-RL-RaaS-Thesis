# Phase 5 — Deployment Robustness Experiments

Phase 5 keeps all trained RL checkpoints fixed and adds controlled perturbations at deployment time.
Nominal behavior is unchanged when no perturbation parameters are supplied.

Supported perturbations:

- **Action delay:** 1, 2, 4 control steps.
- **Action noise:** Gaussian sigma 0.01, 0.02, 0.04 in the normalized [-1, 1] action space (0.5%, 1%, 2% of the full span).
- **Command dropout:** 1%, 5%, 10%, holding the previous executed action when an update is dropped.
- **Normalized observation noise:** sigma 0.01, 0.03, 0.05, applied after observation normalization.

The same environment seeds and deterministic perturbation RNG seeds are reused across condition levels for paired reproducibility.

## Recommended workflow

1. Keep the Phase 4 policy registry frozen.
2. Start API and real MuJoCo worker.
3. Run the 20-seed latency pilot first:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_robustness_pilot.ps1 -Family latency -Count 20 -StartSeed 1
```

4. Inspect the summary and replays before running other families.
5. Pilot `action_noise`, `dropout`, and `obs_noise` the same way.
6. Only after validating magnitudes, run the final 100-seed suite with `run_robustness_suite.ps1`.

Results are written to `data\experiments\robustness` as detailed CSV, summary CSV, and JSON.

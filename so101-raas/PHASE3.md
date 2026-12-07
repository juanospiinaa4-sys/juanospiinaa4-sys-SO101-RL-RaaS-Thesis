# Phase 3 — Telemetry, Analytics, and Reproducible Experiments

This upgrade turns the working real MuJoCo RaaS path into a thesis-oriented evaluation platform.

Adds:
- live JSON telemetry per robot and `GET /robots/{robot_id}/telemetry`;
- progress, reward, elapsed time, task/policy metadata in the dashboard;
- analytics by capability (success rate, mean execution time, steps, return);
- sequential reproducible batch experiments that export CSV and JSON;
- graceful MJPEG disconnect handling to reduce shutdown noise on Windows.

## Batch example

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_batch_experiment.ps1 `
  -Capability pick_and_place `
  -Count 100 `
  -StartSeed 1
```

Outputs are written to `data\experiments`.

# Phase 1 — Capability Registry

This upgrade changes the RaaS MVP from a hard-coded Pick & Place mock service to a five-capability registry:
Touch, LookAt, Move, Pick & Lift, and Pick & Place.

It does **not** yet run the trained checkpoint in MuJoCo. Keep `RAAS_EXECUTOR=mock` for this phase.
The goal is to validate API/task routing and the new dashboard before the real MuJoCo executor and live video are added.

After copying the files:

```powershell
cd C:\RobotReachProject\so101-raas
uv sync
powershell -ExecutionPolicy Bypass -File .\scripts\verify_capabilities.ps1
```

Then stop and restart API, worker and dashboard.

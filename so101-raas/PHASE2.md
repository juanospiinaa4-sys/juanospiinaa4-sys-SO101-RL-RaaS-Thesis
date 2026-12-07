# Phase 2 — Real MuJoCo deployment + in-page simulation

This upgrade adds the first real RaaS deployment path:

- `RAAS_EXECUTOR=nexus_mujoco`
- capability-specific checkpoint loading
- deterministic MuJoCo rollout using the saved observation layout and normalization stats
- live JPEG/MJPEG simulation feed
- MP4 replay for every completed real job
- `/tasks/{id}/video`
- `/robots/{id}/stream.mjpg`

## Windows activation

1. Keep `RAAS_EXECUTOR=mock` until the upgrade is copied and synced.
2. Run `uv sync` in `C:\RobotReachProject\so101-raas`.
3. Run `powershell -ExecutionPolicy Bypass -File .\scripts\setup_nexus_windows.ps1`.
4. Inspect checkpoint keys with `powershell -ExecutionPolicy Bypass -File .\scripts\inspect_checkpoints.ps1`.
5. Enable real execution with `powershell -ExecutionPolicy Bypass -File .\scripts\enable_real_mujoco.ps1`.
6. Start API, worker, dashboard in separate PowerShell windows.
7. Submit one `Pick & Place` job with seed 12345.

The live panel uses the worker-written frame at `data/live/SO101-01.jpg`. Every real job is also written to `data/videos/<task_id>.mp4`.

# SO101 RaaS — Thesis Platform

Windows 11 Robotics-as-a-Service layer for trained SO101-Nexus reinforcement-learning capabilities.

## Phase 1 status

The platform currently provides:

- FastAPI job API and persistent SQLite job queue
- Worker/fleet registration and heartbeats
- Streamlit control center
- Capability registry for Touch, LookAt, Move, Pick & Lift, and Pick & Place
- Checkpoint readiness validation
- Mock execution across all five capabilities

Phase 2 will replace the mock executor with a real MuJoCo deployment executor and add simulation frames/video to the dashboard.

## Windows quick start

```powershell
cd C:\RobotReachProject\so101-raas
uv sync
powershell -ExecutionPolicy Bypass -File .\scripts\verify_capabilities.ps1
```

Keep `.env` on:

```text
RAAS_EXECUTOR=mock
```

Start three PowerShell windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_api.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_worker.ps1 -RobotId SO101-01
```

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_dashboard.ps1
```

Open `http://localhost:8000/docs` and `http://localhost:8501`.

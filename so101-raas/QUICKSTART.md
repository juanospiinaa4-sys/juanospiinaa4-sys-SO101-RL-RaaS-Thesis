# SO101 RaaS — Windows 11 Quick Start

This version is intended for **Windows 11 + PowerShell**. It does not require WSL.

Recommended layout:

```text
C:\RobotReachProject\
├── so101-nexus\
└── so101-raas\
```

## 1. Extract

From PowerShell in `C:\RobotReachProject`:

```powershell
Expand-Archive -Path .\so101-raas-windows.zip -DestinationPath .\
```

If you already extracted the folder, skip this step.

## 2. Set up RaaS in mock mode

```powershell
cd C:\RobotReachProject\so101-raas
Copy-Item .env.example .env -ErrorAction SilentlyContinue
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
```

The default `.env` uses:

```env
RAAS_EXECUTOR=mock
```

## 3. Start API

PowerShell terminal 1:

```powershell
cd C:\RobotReachProject\so101-raas
powershell -ExecutionPolicy Bypass -File .\scripts\run_api.ps1
```

Open `http://localhost:8000/docs`.

## 4. Start one mock robot

PowerShell terminal 2:

```powershell
cd C:\RobotReachProject\so101-raas
powershell -ExecutionPolicy Bypass -File .\scripts\run_worker.ps1 -RobotId SO101-01
```

## 5. Start dashboard

PowerShell terminal 3:

```powershell
cd C:\RobotReachProject\so101-raas
powershell -ExecutionPolicy Bypass -File .\scripts\run_dashboard.ps1
```

Open `http://localhost:8501`.

## 6. Connect the trained SO101-Nexus policy

Edit `.env` and set real Windows paths. Forward slashes are recommended inside `.env`:

```env
RAAS_EXECUTOR=nexus_warp
RAAS_NEXUS_ROOT=C:/RobotReachProject/so101-nexus
RAAS_CHECKPOINT=C:/RobotReachProject/so101-nexus/runs/YOUR_PICK_AND_PLACE_RUN/best_agent.pt
RAAS_ENV_ID=WarpPickAndPlace-v1
RAAS_DEVICE=cuda
```

Find checkpoints:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\find_checkpoints.ps1
```

Install the RaaS dependencies into the existing Nexus `uv` environment and verify CUDA:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_nexus_windows.ps1
```

Then start the real GPU worker:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_worker.ps1 -RobotId SO101-01
```

The API and dashboard may remain running in their own terminals.

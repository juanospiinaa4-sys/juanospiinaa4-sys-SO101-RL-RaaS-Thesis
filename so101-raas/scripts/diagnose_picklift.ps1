param(
    [int]$Count = 20,
    [int]$StartSeed = 1,
    [string]$Api = "http://127.0.0.1:8000"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$NexusPython = "C:\RobotReachProject\so101-nexus\.venv\Scripts\python.exe"
$Checkpoint = "C:\RobotReachProject\so101-nexus\runs\WarpPickLift-v1__bc_ppo__3__1788546912\best_eval_agent.pt"

Write-Host "[PickLift] checkpoint metadata" -ForegroundColor Cyan
& $NexusPython -c "import torch; p=r'$Checkpoint'; c=torch.load(p,map_location='cpu',weights_only=False); keys=['checkpoint_kind','eval_success','eval_return','success','step','env_state_names']; print({k:c.get(k) for k in keys})"

Write-Host "`n[PickLift] RaaS qualification" -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "run_qualification_suite.ps1") -Count $Count -StartSeed $StartSeed -Capabilities "pick_lift" -Api $Api
exit $LASTEXITCODE

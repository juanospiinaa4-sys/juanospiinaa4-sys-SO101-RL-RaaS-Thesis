param(
    [ValidateSet("latency", "action_noise", "dropout", "obs_noise")]
    [string]$Family,
    [int]$Count = 100,
    [int]$StartSeed = 1,
    [string]$Capabilities = "touch,look_at,move,pick_lift,pick_and_place"
)

if ([string]::IsNullOrWhiteSpace($Family)) {
    throw "Specify -Family latency, action_noise, dropout, or obs_noise"
}

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

& $Python `
    (Join-Path $ProjectRoot "experiments\robustness_suite.py") `
    --family $Family `
    --capabilities $Capabilities `
    --count $Count `
    --start-seed $StartSeed `
    --frame-every 32

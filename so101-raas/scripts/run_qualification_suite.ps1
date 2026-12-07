param(
    [int]$Count = 20,
    [int]$StartSeed = 1,
    [string]$Capabilities = "touch,look_at,move,pick_lift,pick_and_place",
    [string]$Api = "http://127.0.0.1:8000"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "RaaS Python not found at $Python. Run uv sync first."
}
& $Python (Join-Path $ProjectRoot "experiments\qualification_suite.py") `
    --capabilities $Capabilities `
    --count $Count `
    --start-seed $StartSeed `
    --api $Api
exit $LASTEXITCODE

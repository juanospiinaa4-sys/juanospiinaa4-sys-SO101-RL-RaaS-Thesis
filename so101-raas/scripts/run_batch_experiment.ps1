param(
    [string]$Capability = "pick_and_place",
    [int]$Count = 10,
    [int]$StartSeed = 1
)

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "RaaS Python not found at $Python. Run uv sync first."
    exit 1
}

& $Python (Join-Path $Root "experiments\batch_experiment.py") `
    --capability $Capability `
    --count $Count `
    --start-seed $StartSeed

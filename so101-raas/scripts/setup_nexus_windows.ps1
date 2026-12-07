$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

function Read-DotEnvValue([string]$Key) {
    $EnvPath = Join-Path $ProjectRoot ".env"
    if (-not (Test-Path $EnvPath)) { return $null }
    $Line = Get-Content $EnvPath | Where-Object { $_ -match "^\s*$([regex]::Escape($Key))\s*=" } | Select-Object -First 1
    if (-not $Line) { return $null }
    return (($Line -split "=", 2)[1]).Trim().Trim('"').Trim("'")
}

$NexusRoot = Read-DotEnvValue "RAAS_NEXUS_ROOT"
if (-not $NexusRoot) { throw "RAAS_NEXUS_ROOT is missing from .env" }
if (-not (Test-Path $NexusRoot)) { throw "SO101-Nexus root not found: $NexusRoot" }

Write-Host "[Nexus] Project: $NexusRoot"
Set-Location $NexusRoot
uv sync --extra warp --extra train
uv pip install -r (Join-Path $ProjectRoot "requirements-raas.txt")

Write-Host ""
Write-Host "Checking PyTorch CUDA detection..."
uv run --no-sync --extra warp --extra train python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA GPU')"

Write-Host ""
Write-Host "Nexus RaaS dependencies are ready."

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv was not found in PATH. Install/repair uv first, then reopen PowerShell."
}

Write-Host "[RaaS] Project: $ProjectRoot"
Write-Host "[RaaS] Syncing Python environment..."
uv sync

New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "data") | Out-Null

$EnvFile = Join-Path $ProjectRoot ".env"
$Example = Join-Path $ProjectRoot ".env.example"
if (-not (Test-Path $EnvFile)) {
    Copy-Item $Example $EnvFile
    Write-Host "[RaaS] Created .env from .env.example"
}

Write-Host ""
Write-Host "Setup complete."
Write-Host "Next: powershell -ExecutionPolicy Bypass -File .\scripts\run_api.ps1"

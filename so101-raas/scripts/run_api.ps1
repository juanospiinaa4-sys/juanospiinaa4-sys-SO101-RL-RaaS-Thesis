$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "RaaS Python environment not found at $Python. Run 'uv sync' first."
}

Write-Host "[RaaS] Starting API with the RaaS virtual environment (reload disabled for Windows stability)." -ForegroundColor Cyan
& $Python -m uvicorn raas.api.main:app --host 0.0.0.0 --port 8000

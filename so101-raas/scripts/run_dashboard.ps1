$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "RaaS Python environment not found at $Python. Run 'uv sync' first."
}

Write-Host "[RaaS] Starting dashboard with the RaaS virtual environment." -ForegroundColor Cyan
& $Python -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501

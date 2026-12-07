$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

Write-Host "[RaaS] Capability registry verification" -ForegroundColor Cyan
uv run python -c "from raas.capabilities import get_capability_registry; r=get_capability_registry(); [print(f'{c.id:16} {c.status:20} {c.deployment_environment:28} {c.policy_version}') for c in r.list()]"

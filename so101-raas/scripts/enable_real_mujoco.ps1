$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$EnvPath = Join-Path $ProjectRoot ".env"
$ExamplePath = Join-Path $ProjectRoot ".env.example"

if (-not (Test-Path $EnvPath)) {
    Copy-Item $ExamplePath $EnvPath
}

$content = Get-Content $EnvPath
$found = $false
$content = $content | ForEach-Object {
    if ($_ -match '^\s*RAAS_EXECUTOR\s*=') {
        $found = $true
        'RAAS_EXECUTOR=nexus_mujoco'
    }
    else { $_ }
}
if (-not $found) { $content += 'RAAS_EXECUTOR=nexus_mujoco' }
$content | Set-Content $EnvPath -Encoding UTF8

Write-Host "[RaaS] Real MuJoCo executor enabled." -ForegroundColor Green
Write-Host "RAAS_EXECUTOR=nexus_mujoco"
Write-Host "Restart the worker after running setup_nexus_windows.ps1."

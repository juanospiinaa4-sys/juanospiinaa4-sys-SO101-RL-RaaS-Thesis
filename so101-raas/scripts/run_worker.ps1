param(
    [string]$RobotId = "SO101-01"
)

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

$Executor = Read-DotEnvValue "RAAS_EXECUTOR"
if (-not $Executor) { $Executor = "mock" }

if ($Executor -like "nexus_*") {
    $NexusRoot = Read-DotEnvValue "RAAS_NEXUS_ROOT"
    if (-not $NexusRoot) { throw "RAAS_NEXUS_ROOT is missing from .env" }
    if (-not (Test-Path $NexusRoot)) { throw "SO101-Nexus root not found: $NexusRoot" }

    $OldPythonPath = $env:PYTHONPATH
    $env:PYTHONPATH = "$ProjectRoot;$NexusRoot"
    try {
        uv run --project $NexusRoot --no-sync --extra warp --extra train python -m raas.worker.main --robot-id $RobotId
    }
    finally {
        $env:PYTHONPATH = $OldPythonPath
    }
}
else {
    uv run python -m raas.worker.main --robot-id $RobotId
}

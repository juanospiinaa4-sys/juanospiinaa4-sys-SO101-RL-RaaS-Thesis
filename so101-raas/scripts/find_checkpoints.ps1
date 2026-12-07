$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$EnvPath = Join-Path $ProjectRoot ".env"
$NexusRoot = "C:\RobotReachProject\so101-nexus"
if (Test-Path $EnvPath) {
    $Line = Get-Content $EnvPath | Where-Object { $_ -match '^\s*RAAS_NEXUS_ROOT\s*=' } | Select-Object -First 1
    if ($Line) { $NexusRoot = (($Line -split '=',2)[1]).Trim().Trim('"').Trim("'") }
}
$Runs = Join-Path $NexusRoot "runs"
if (-not (Test-Path $Runs)) { throw "Runs directory not found: $Runs" }
Get-ChildItem -Path $Runs -Filter best_agent.pt -Recurse -File | Select-Object FullName, Length, LastWriteTime | Format-Table -AutoSize

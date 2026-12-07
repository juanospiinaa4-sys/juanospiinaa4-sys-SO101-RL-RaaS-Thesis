$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$NexusRoot = "C:\RobotReachProject\so101-nexus"
$OldPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = "$ProjectRoot;$NexusRoot"
try {
    uv run --project $NexusRoot --no-sync --extra warp --extra train python -c "from raas.capabilities import get_capability_registry; import torch; [print(c.id, 'keys=', sorted(torch.load(c.checkpoint, map_location='cpu', weights_only=False).keys())) for c in get_capability_registry().list()]"
}
finally {
    $env:PYTHONPATH = $OldPythonPath
}

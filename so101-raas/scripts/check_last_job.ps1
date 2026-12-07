$ErrorActionPreference = "Stop"
$api = "http://127.0.0.1:8000"
try {
    $tasks = Invoke-RestMethod -Uri "$api/tasks?limit=1" -Method Get
    if (-not $tasks -or $tasks.Count -eq 0) {
        Write-Host "[RaaS] No jobs found."
        exit 0
    }
    $job = $tasks[0]
    Write-Host "[RaaS] Last job"
    Write-Host "id=$($job.id)"
    Write-Host "task=$($job.task_type)"
    Write-Host "status=$($job.status)"
    Write-Host "robot=$($job.robot_id)"
    if ($job.result) {
        Write-Host "success=$($job.result.success)"
        Write-Host "steps=$($job.result.steps)"
        Write-Host "return=$($job.result.episode_return)"
        Write-Host "execution_time=$($job.result.execution_time)"
        Write-Host "failure_reason=$($job.result.failure_reason)"
        if ($job.result.metrics.video_url) {
            Write-Host "video_url=$api$($job.result.metrics.video_url)"
        }
    }
} catch {
    Write-Error "Could not query RaaS API: $($_.Exception.Message)"
    exit 1
}

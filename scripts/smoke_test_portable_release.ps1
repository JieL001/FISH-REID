param(
    [string]$PackagePath = "dist\industrial_fish_measurement_reid_portable"
)

$ErrorActionPreference = "Stop"

$ResolvedPackage = [System.IO.Path]::GetFullPath($PackagePath)
if (-not (Test-Path -LiteralPath $ResolvedPackage)) {
    throw "Portable package not found: $ResolvedPackage"
}

$originalLocation = Get-Location
try {
    Set-Location -LiteralPath $ResolvedPackage

    Write-Host "Checking portable package before lifecycle run..."
    python scripts\check_project_readiness.py | Tee-Object -FilePath portable_readiness_before.json | Out-Host

    Write-Host "Running open-cohort lifecycle demo inside portable package..."
    powershell -ExecutionPolicy Bypass -File scripts\run_open_cohort_lifecycle_demo.ps1

    Write-Host "Checking portable package after lifecycle run..."
    python scripts\check_project_readiness.py | Tee-Object -FilePath portable_readiness_after.json | Out-Host

    $report = Get-Content -LiteralPath portable_readiness_after.json -Raw | ConvertFrom-Json
    if (-not $report.standalone_engineering_flow) {
        throw "standalone_engineering_flow is false"
    }
    if (-not $report.open_cohort_lifecycle_ready) {
        throw "open_cohort_lifecycle_ready is false"
    }
    if (-not $report.open_cohort_lifecycle_outputs.closed_loop_pass) {
        throw "closed_loop_pass is false"
    }
    if ($report.open_cohort_lifecycle_outputs.after_continual_unknown_observations -ne 0) {
        throw "Expected zero unknown observations after continual update"
    }

    Write-Host "Portable smoke test passed: $ResolvedPackage"
}
finally {
    Set-Location -LiteralPath $originalLocation
}

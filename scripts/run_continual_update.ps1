param(
    [string]$RunDir = "outputs\deploy_inference",
    [string]$Job = "",
    [string]$Dataset = "data\demo_dataset",
    [string]$ModelDir = "models",
    [string]$Bundle = "deploy_bundle",
    [double]$Threshold = 0.82,
    [switch]$PrepareDeepTrainingPlan,
    [switch]$NoRefreshBundle
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ([string]::IsNullOrWhiteSpace($Job)) {
    $jobFiles = Get-ChildItem -Path (Join-Path $RunDir "continual_jobs") -Filter "*.json" -ErrorAction Stop | Sort-Object LastWriteTime -Descending
    if ($jobFiles.Count -eq 0) {
        throw "No continual job found under $RunDir\continual_jobs"
    }
    $Job = $jobFiles[0].FullName
}

python scripts\14_apply_continual_job.py --job $Job --model-dir $ModelDir --threshold $Threshold

if (-not $NoRefreshBundle) {
    powershell -ExecutionPolicy Bypass -File scripts\export_deploy.ps1 -ModelDir $ModelDir -Bundle $Bundle
}

if ($PrepareDeepTrainingPlan) {
    powershell -ExecutionPolicy Bypass -File scripts\train_cadl_clipreid.ps1 -Dataset $Dataset -OutputDir outputs\continual_cadl_clipreid_plan
}

Write-Host "Continual update applied. Rebuilt gallery is under $ModelDir"
if (-not $NoRefreshBundle) {
    Write-Host "Deployment bundle refreshed under $Bundle"
}

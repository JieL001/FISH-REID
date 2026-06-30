param(
    [string]$Dataset = "data\demo_dataset",
    [string]$Bundle = "deploy_bundle",
    [string]$Output = "outputs\deploy_inference"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (Test-Path $Output) {
    Remove-Item -LiteralPath $Output -Recurse -Force
}

python scripts\13_infer_deployment.py --dataset $Dataset --bundle $Bundle --output $Output
python scripts\32_results_to_sqlite.py --results "$Output\results" --db "outputs\fish_observations.sqlite"
python scripts\33_export_static_dashboard.py --run-dir $Output --output "outputs\dashboard"
python scripts\34_render_result_video.py --frames "$Output\visualizations" --output "$Output\result_video.mp4" --fps 12

Write-Host "Deployment inference completed. See $Output"
Write-Host "SQLite database: outputs\fish_observations.sqlite"
Write-Host "Dashboard: outputs\dashboard\index.html"

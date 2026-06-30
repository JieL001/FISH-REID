$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$OutputDir = "outputs\demo_run"
if (Test-Path $OutputDir) {
    Remove-Item -LiteralPath $OutputDir -Recurse -Force
}

python scripts\01_make_demo_dataset.py --output data\demo_dataset --frames 24
python scripts\02_build_gallery.py --dataset data\demo_dataset --output $OutputDir\gallery.json --threshold 0.82
python scripts\03_run_inference.py --dataset data\demo_dataset --gallery $OutputDir\gallery.json --output $OutputDir
python scripts\32_results_to_sqlite.py --results $OutputDir\results --db outputs\demo_observations.sqlite
python scripts\33_export_static_dashboard.py --run-dir $OutputDir --output outputs\demo_dashboard
python scripts\34_render_result_video.py --frames $OutputDir\visualizations --output $OutputDir\result_video.mp4 --fps 12
python scripts\04_enroll_new_identity.py --run $OutputDir --dataset data\demo_dataset --new-id F004 --gallery-output $OutputDir\gallery_after_enrollment.json
python scripts\05_create_continual_job.py --run $OutputDir --dataset data\demo_dataset
$LatestJob = Get-ChildItem -Path "$OutputDir\continual_jobs" -Filter "*.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python scripts\14_apply_continual_job.py --job $LatestJob.FullName --model-dir models --threshold 0.82
python scripts\06_export_training_sets.py --dataset data\demo_dataset --output outputs\demo_training_export

Write-Host "Demo completed. See $OutputDir"

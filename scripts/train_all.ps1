param(
    [string]$Dataset = "data\demo_dataset",
    [string]$ModelDir = "models",
    [double]$Threshold = 0.82,
    [switch]$MakeDemo
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($MakeDemo -or -not (Test-Path $Dataset)) {
    python scripts\01_make_demo_dataset.py --output $Dataset --frames 24
}

python scripts\06_export_training_sets.py --dataset $Dataset --output outputs\training_export
python scripts\10_train_reid_model.py --dataset $Dataset --model-dir $ModelDir --threshold $Threshold
python scripts\11_train_measurement_calibration.py --dataset $Dataset --model-dir $ModelDir

Write-Host "Training completed. Models are in $ModelDir"

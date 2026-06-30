param(
    [string]$Dataset = "data\demo_dataset",
    [string]$ExportDir = "outputs\measurement_training_export",
    [string]$OutputDir = "outputs\measurement_train_plan",
    [string]$Trainer = "yolo",
    [string]$BaseModel = "yolov8n-pose.pt",
    [int]$Epochs = 100,
    [int]$ImageSize = 640,
    [string]$Device = "0",
    [switch]$Run
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

python scripts\06_export_training_sets.py --dataset $Dataset --output $ExportDir

$poseDir = Join-Path $ExportDir "measurement_yolo_pose"
$datasetYaml = Join-Path $poseDir "dataset.yaml"
$commandPath = Join-Path $OutputDir "run_measurement_training.ps1"
$manifestPath = Join-Path $OutputDir "measurement_training_manifest.json"

$cmdLines = @(
    '$ErrorActionPreference = "Stop"',
    "Set-Location `"$Root`"",
    "$Trainer pose train data=`"$datasetYaml`" model=`"$BaseModel`" epochs=$Epochs imgsz=$ImageSize device=$Device project=`"models\fish_measurement`" name=`"detector_keypoint_geometry`""
)
$cmdLines -join [Environment]::NewLine | Set-Content -Encoding UTF8 $commandPath

$manifest = [ordered]@{
    stage = "measurement_training_plan"
    dataset = $Dataset
    exported_pose_dataset = $poseDir
    dataset_yaml = $datasetYaml
    output_dir = $OutputDir
    trainer = $Trainer
    base_model = $BaseModel
    epochs = $Epochs
    image_size = $ImageSize
    device = $Device
    command_file = $commandPath
    training_started = [bool]$Run
    note = "Default mode only prepares detector/keypoint/geometry training data and command. Use -Run after installing the production measurement trainer."
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $manifestPath

Write-Host "Measurement training data and command are ready:"
Write-Host "  Export:   $poseDir"
Write-Host "  Manifest: $manifestPath"
Write-Host "  Command:  $commandPath"

if ($Run) {
    powershell -ExecutionPolicy Bypass -File $commandPath
}

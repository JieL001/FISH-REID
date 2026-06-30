param(
    [string]$Dataset = "data\demo_dataset",
    [string]$ExportDir = "outputs\cadl_clipreid_training_export",
    [string]$OutputDir = "outputs\cadl_clipreid_train_plan",
    [string]$FastReIDRoot = "",
    [string]$TrainScript = "",
    [string]$ConfigFile = "configs\cadl_clipreid\cadl_clipreid_market.yml",
    [string]$Weights = "",
    [string]$Seeds = "2024,3407,3447",
    [string]$PretrainPath = "models\cadl_clipreid\clip_vit_b16_fastreid.pth",
    [int]$NumGpus = 1,
    [int]$Epochs = 120,
    [int]$Batch = 32,
    [int]$TestBatch = 128,
    [int]$Workers = 8,
    [string]$Device = "cuda",
    [switch]$Run
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

python scripts\06_export_training_sets.py --dataset $Dataset --output $ExportDir

if ([string]::IsNullOrWhiteSpace($TrainScript)) {
    if (-not [string]::IsNullOrWhiteSpace($FastReIDRoot)) {
        $TrainScript = Join-Path $FastReIDRoot "train_by_config.py"
    } else {
        $Parent = Split-Path -Parent $Root
        $Candidate = Join-Path $Parent "train_by_config.py"
        if (Test-Path $Candidate) {
            $TrainScript = $Candidate
            $FastReIDRoot = $Parent
        } else {
            $TrainScript = "train_by_config.py"
        }
    }
}

$marketDir = Join-Path $ExportDir "fastreid_market"
$configAbs = (Resolve-Path $ConfigFile).Path
$marketAbs = (Resolve-Path $marketDir).Path
$pretrainAbs = if (Test-Path $PretrainPath) { (Resolve-Path $PretrainPath).Path } else { (Join-Path $Root $PretrainPath) }
$commandPath = Join-Path $OutputDir "run_cadl_clipreid_training.ps1"
$manifestPath = Join-Path $OutputDir "cadl_clipreid_training_manifest.json"
$seedList = $Seeds.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }

$cmdLines = @(
    '$ErrorActionPreference = "Stop"',
    "Set-Location `"$Root`"",
    "`$env:FASTREID_DATASETS = `"$marketAbs`"",
    "`$env:CUDA_VISIBLE_DEVICES = `"0`""
)
foreach ($seed in $seedList) {
    $seedOutput = Join-Path $Root "models\cadl_clipreid\train_runs\seed$seed"
    $line = "python `"$TrainScript`" --config `"$configAbs`" --num-gpus $NumGpus --seed $seed --epochs $Epochs --batch $Batch --test-batch $TestBatch --workers $Workers --amp true --output-dir `"$seedOutput`" --opts MODEL.DEVICE `"$Device`" MODEL.BACKBONE.PRETRAIN_PATH `"$pretrainAbs`""
    if (-not [string]::IsNullOrWhiteSpace($Weights)) {
        $line += " MODEL.WEIGHTS `"$Weights`""
    }
    $cmdLines += $line
}
$cmdLines -join [Environment]::NewLine | Set-Content -Encoding UTF8 $commandPath

$manifest = [ordered]@{
    stage = "cadl_clipreid_training_plan"
    dataset = $Dataset
    exported_market_dataset = $marketAbs
    output_dir = $OutputDir
    fastreid_root = $FastReIDRoot
    train_script = $TrainScript
    config_file = $configAbs
    weights = $Weights
    pretrain_path = $pretrainAbs
    seeds = $Seeds
    num_gpus = $NumGpus
    epochs = $Epochs
    batch = $Batch
    test_batch = $TestBatch
    workers = $Workers
    device = $Device
    command_file = $commandPath
    training_started = [bool]$Run
    note = "Default mode only prepares CADL/CLIP-ReID training data and command. Use -Run after verifying the real FastReID/CADL recipe."
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $manifestPath

Write-Host "CADL/CLIP-ReID training data and command are ready:"
Write-Host "  Export:   $marketDir"
Write-Host "  Manifest: $manifestPath"
Write-Host "  Command:  $commandPath"

if ($Run) {
    if (-not (Test-Path $TrainScript)) {
        throw "Train script not found: $TrainScript"
    }
    powershell -ExecutionPolicy Bypass -File $commandPath
}

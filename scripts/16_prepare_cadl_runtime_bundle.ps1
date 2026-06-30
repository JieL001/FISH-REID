param(
    [string]$Bundle = "deploy_bundle",
    [string]$Checkpoint = "models\cadl_clipreid\model_best.pth",
    [string]$Config = "configs\cadl_clipreid\cadl_clipreid_market.yml",
    [string]$Runtime = "runtime\cadl_clipreid_runtime.py",
    [string]$Gallery = "models\cadl_clipreid\cadl_gallery.json",
    [string]$Device = "cuda",
    [switch]$AllowMissingCheckpoint
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

New-Item -ItemType Directory -Force -Path $Bundle | Out-Null

if (-not (Test-Path $Config)) {
    throw "CADL config not found: $Config"
}
if (-not (Test-Path $Runtime)) {
    throw "CADL runtime not found: $Runtime"
}
$checkpointExists = Test-Path $Checkpoint
$galleryExists = Test-Path $Gallery

if (-not $checkpointExists -and -not $AllowMissingCheckpoint) {
    throw "CADL checkpoint not found: $Checkpoint. Train the model first or pass -AllowMissingCheckpoint to prepare placeholders."
}
if (-not $galleryExists -and -not $AllowMissingCheckpoint) {
    throw "CADL gallery not found: $Gallery. Build it with scripts/15_build_cadl_gallery.py after training."
}

$runtimeName = Split-Path -Leaf $Runtime
$configName = Split-Path -Leaf $Config
$checkpointName = Split-Path -Leaf $Checkpoint
$galleryName = Split-Path -Leaf $Gallery

Copy-Item -LiteralPath $Runtime -Destination (Join-Path $Bundle $runtimeName) -Force
Copy-Item -LiteralPath $Config -Destination (Join-Path $Bundle $configName) -Force
if ($checkpointExists) {
    Copy-Item -LiteralPath $Checkpoint -Destination (Join-Path $Bundle $checkpointName) -Force
}
if ($galleryExists) {
    Copy-Item -LiteralPath $Gallery -Destination (Join-Path $Bundle $galleryName) -Force
}

$backend = [ordered]@{
    enabled = ($checkpointExists -and $galleryExists)
    kind = "cadl_clipreid"
    gallery = $galleryName
    backend_module = $runtimeName
    config_path = $configName
    checkpoint_path = $checkpointName
    device = $Device
}
$backendName = if ($backend.enabled) { "reid_backend.json" } else { "reid_backend.pending.json" }
$backendPath = Join-Path $Bundle $backendName
$backend | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $backendPath
if (-not $backend.enabled) {
    $activeBackend = Join-Path $Bundle "reid_backend.json"
    if (Test-Path $activeBackend) {
        $old = Get-Content -Raw $activeBackend | ConvertFrom-Json
        if ($old.gallery -eq $galleryName -and $old.checkpoint_path -eq $checkpointName) {
            Remove-Item -LiteralPath $activeBackend -Force
        }
    }
}

Write-Host "CADL/CLIP-ReID runtime bundle prepared:"
Write-Host "  Bundle:     $Bundle"
Write-Host "  Backend:    $backendPath"
Write-Host "  Runtime:    $runtimeName"
Write-Host "  Config:     $configName"
Write-Host "  Checkpoint: $checkpointName"
Write-Host "  Gallery:    $galleryName"

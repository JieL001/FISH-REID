param(
    [string]$OutputRoot = "dist",
    [string]$PackageName = "industrial_fish_measurement_reid_portable",
    [switch]$IncludeDemoData,
    [switch]$IncludeGeneratedModels,
    [switch]$IncludeCadlWeights
)

$ErrorActionPreference = "Stop"

$SourceRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$DistRoot = [System.IO.Path]::GetFullPath((Join-Path $SourceRoot $OutputRoot))
$TargetRoot = [System.IO.Path]::GetFullPath((Join-Path $DistRoot $PackageName))

if (-not $TargetRoot.StartsWith($DistRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to write outside dist root: $TargetRoot"
}

New-Item -ItemType Directory -Force -Path $DistRoot | Out-Null
if (Test-Path -LiteralPath $TargetRoot) {
    Remove-Item -LiteralPath $TargetRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $TargetRoot | Out-Null

$ExcludeDirs = @("__pycache__", ".pytest_cache", ".mypy_cache")
$ExcludeFilePatterns = @("*.pyc", "*.pyo")

function Copy-CleanTree {
    param(
        [Parameter(Mandatory=$true)][string]$From,
        [Parameter(Mandatory=$true)][string]$To
    )
    $fromPath = Resolve-Path $From
    New-Item -ItemType Directory -Force -Path $To | Out-Null
    Get-ChildItem -LiteralPath $fromPath -Recurse -Force | ForEach-Object {
        $relative = $_.FullName.Substring($fromPath.Path.Length).TrimStart("\", "/")
        if ([string]::IsNullOrWhiteSpace($relative)) {
            return
        }
        $parts = $relative -split "[\\/]"
        if ($parts | Where-Object { $ExcludeDirs -contains $_ }) {
            return
        }
        if (-not $_.PSIsContainer) {
            foreach ($pattern in $ExcludeFilePatterns) {
                if ($_.Name -like $pattern) {
                    return
                }
            }
        }
        $dest = Join-Path $To $relative
        if ($_.PSIsContainer) {
            New-Item -ItemType Directory -Force -Path $dest | Out-Null
        } else {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
            Copy-Item -LiteralPath $_.FullName -Destination $dest -Force
        }
    }
}

function Copy-FileIfExists {
    param([string]$RelativePath)
    $src = Join-Path $SourceRoot $RelativePath
    if (Test-Path -LiteralPath $src) {
        $dst = Join-Path $TargetRoot $RelativePath
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }
}

$TopFiles = @(
    ".gitignore",
    "START_HERE.md",
    "README.md",
    "CAPABILITY_STATUS.md",
    "requirements.txt",
    "USAGE.md",
    "使用说明.md",
    "使用说明.md"
)
foreach ($file in $TopFiles) {
    Copy-FileIfExists $file
}
Copy-FileIfExists "使用说明.md"

$Dirs = @("configs", "docs", "envs", "runtime", "scripts", "src")
foreach ($dir in $Dirs) {
    Copy-CleanTree -From (Join-Path $SourceRoot $dir) -To (Join-Path $TargetRoot $dir)
}

New-Item -ItemType Directory -Force -Path (Join-Path $TargetRoot "data") | Out-Null
Copy-FileIfExists "data\README.md"
if ($IncludeDemoData -and (Test-Path -LiteralPath (Join-Path $SourceRoot "data\demo_dataset"))) {
    Copy-CleanTree -From (Join-Path $SourceRoot "data\demo_dataset") -To (Join-Path $TargetRoot "data\demo_dataset")
}

New-Item -ItemType Directory -Force -Path (Join-Path $TargetRoot "models") | Out-Null
$modelReadme = @"
# Models

The portable package does not include large production checkpoints by default.

Run scripts\run_open_cohort_lifecycle_demo.ps1 to create the built-in demo models.
Place production CADL/CLIP-ReID and measurement weights here when available.

Expected production paths:

```text
models\cadl_clipreid\model_best.pth
models\fish_measurement\*.pt
```

Use -IncludeCadlWeights when building the portable release if the CADL/CLIP-ReID
checkpoint should be copied into the package. Measurement checkpoints are kept
external by default because different farms may use different detector,
segmentation, keypoint, or stereo-measurement backends.
"@
Set-Content -LiteralPath (Join-Path $TargetRoot "models\README.md") -Value $modelReadme -Encoding UTF8

if ($IncludeGeneratedModels) {
    foreach ($file in @("models\reid_gallery.json", "models\measurement_calibration.json", "models\reid_train_report.json", "models\continual_update_report.json")) {
        Copy-FileIfExists $file
    }
}

if ($IncludeCadlWeights -and (Test-Path -LiteralPath (Join-Path $SourceRoot "models\cadl_clipreid"))) {
    Copy-CleanTree -From (Join-Path $SourceRoot "models\cadl_clipreid") -To (Join-Path $TargetRoot "models\cadl_clipreid")
}

$manifest = [ordered]@{
    package_name = $PackageName
    include_demo_data = [bool]$IncludeDemoData
    include_generated_models = [bool]$IncludeGeneratedModels
    include_cadl_weights = [bool]$IncludeCadlWeights
    production_cadl_weights_packaged = [bool]($IncludeCadlWeights -and (Test-Path -LiteralPath (Join-Path $TargetRoot "models\cadl_clipreid\model_best.pth")))
    production_measurement_weights_packaged = [bool](Test-Path -LiteralPath (Join-Path $TargetRoot "models\fish_measurement"))
    generated_at = [DateTimeOffset]::Now.ToString("o")
    package_root = "."
    entrypoints = @(
        "scripts\run_open_cohort_lifecycle_demo.ps1",
        "scripts\run_full_project.ps1",
        "scripts\check_project_readiness.py"
    )
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $TargetRoot "portable_release_manifest.json") -Encoding UTF8

Write-Host "Portable release created: $TargetRoot"
Write-Host "Smoke test with:"
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\smoke_test_portable_release.ps1 -PackagePath `"$TargetRoot`""

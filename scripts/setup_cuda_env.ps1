param(
    [string]$EnvName = "cadl_cuda121",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$EnvFile = Join-Path $ProjectRoot "envs\cadl_cuda121.yml"

if (-not (Test-Path -LiteralPath $EnvFile)) {
    throw "Environment file not found: $EnvFile"
}

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "conda is not available in PATH. Open a Miniforge/Anaconda PowerShell prompt first."
}

$existing = conda env list | Select-String -Pattern "^\s*$EnvName\s+"
if ($existing) {
    if (-not $Force) {
        Write-Host "Environment '$EnvName' already exists. Use -Force to recreate it." -ForegroundColor Yellow
        Write-Host "Verify with: powershell -ExecutionPolicy Bypass -File scripts\check_cuda_env.ps1 -EnvName $EnvName"
        exit 0
    }
    conda env remove -n $EnvName -y
}

conda env create -n $EnvName -f $EnvFile

Write-Host ""
Write-Host "CUDA environment created: $EnvName" -ForegroundColor Green
Write-Host "Verify with:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\check_cuda_env.ps1 -EnvName $EnvName"

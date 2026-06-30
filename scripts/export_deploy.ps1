param(
    [string]$ModelDir = "models",
    [string]$Bundle = "deploy_bundle"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (Test-Path $Bundle) {
    Remove-Item -LiteralPath $Bundle -Recurse -Force
}

python scripts\12_export_deployment_bundle.py --model-dir $ModelDir --output $Bundle

Write-Host "Deployment bundle exported to $Bundle"

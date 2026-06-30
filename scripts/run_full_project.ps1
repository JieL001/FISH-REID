$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1 -Dataset data\demo_dataset -ModelDir models -MakeDemo
powershell -ExecutionPolicy Bypass -File scripts\export_deploy.ps1 -ModelDir models -Bundle deploy_bundle
powershell -ExecutionPolicy Bypass -File scripts\infer_deploy.ps1 -Dataset data\demo_dataset -Bundle deploy_bundle -Output outputs\deploy_inference
python scripts\35_export_identity_observations.py --results outputs\deploy_inference\results --output outputs\identity_observations
python scripts\36_build_identity_profiles.py --observations outputs\identity_observations\identity_measurement_observations.csv --output outputs\identity_profiles

Write-Host "Standalone train-deploy-infer flow completed."

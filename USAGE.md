# Usage Guide

This folder is a standalone engineering package for fish detection,
measurement, ReID, new-individual enrollment, and continual identity update.

## 1. Install

```powershell
pip install -r requirements.txt
```

For GPU workflows, use the provided CUDA environment:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_cuda_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\check_cuda_env.ps1
```

## 2. Run the built-in lifecycle demo

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_open_cohort_lifecycle_demo.ps1
python scripts\check_project_readiness.py
```

This verifies the engineering loop: dataset preparation, identity memory,
unknown routing, new-ID staging, gallery update, Bayesian/conformal decision
logic, morphometric fusion, video-level identity metrics, and mask-geometry
validation.

## 3. Use a real dataset

Prepare the dataset as:

```text
data/your_dataset/
  images/
  annotations/
  reference_crops/
    F001/
    F002/
```

Then run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1 -Dataset data\your_dataset
powershell -ExecutionPolicy Bypass -File scripts\export_deploy.ps1
powershell -ExecutionPolicy Bypass -File scripts\infer_deploy.ps1 -Dataset data\your_dataset
```

## 4. Connect production CADL/CLIP-ReID

The package includes configuration and runtime adapters, but production
checkpoints are not bundled by default.

Expected path:

```text
models/cadl_clipreid/model_best.pth
models/cadl_clipreid/cadl_gallery.json
```

Prepare the training command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_cadl_clipreid.ps1 -Dataset data\your_dataset
```

Run heavy training only after checking the generated manifest:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_cadl_clipreid.ps1 -Dataset data\your_dataset -Run
```

## 5. Connect production measurement

The default measurement flow is a lightweight engineering implementation.
Production deployment should provide either external measurement JSON results
or a Python measurement backend configured through:

```text
configs/measurement_backend.template.json
src/fish_industrial/backends/measurement_backend.py
```

## 6. Production boundary

The current package proves the workflow is runnable and portable. Strong
research or farm-deployment claims still require real prospective data with
true individual IDs, long-term observations, new/retired fish events, and
production detector/measurement checkpoints.

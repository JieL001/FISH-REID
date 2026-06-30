# Industrial Fish Measurement + ReID Platform

This is a standalone engineering project for fish detection, geometric
measurement, individual ReID, new-fish enrollment, and continual-data
management. The folder is designed to be copied to another machine and run with
only the dataset, Python environment, and model files.

The current package is runnable end-to-end with built-in demonstration data.
Deep training is not launched by default; the CADL/CLIP-ReID and measurement
training scripts prepare data and command manifests so GPU training can be
started deliberately after the real recipes are verified.

## CUDA Conda Environment

The project includes a CUDA 12.1 conda environment file for CADL/CLIP-ReID and
measurement-model development:

```text
envs/cadl_cuda121.yml
```

Create and verify it on a GPU workstation:

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/setup_cuda_env.ps1
powershell -ExecutionPolicy Bypass -File scripts/check_cuda_env.ps1
```

The check must report `cuda_available: True` before running GPU training. The
environment installs PyTorch with the CUDA runtime through conda; it does not
install or replace the NVIDIA driver.

## Quick Start

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/run_full_project.ps1
```

This creates:

```text
models/
deploy_bundle/
outputs/deploy_inference/
outputs/identity_observations/
outputs/identity_profiles/
outputs/identity_memory/
outputs/identity_memory_dashboard/index.html
outputs/fish_observations.sqlite
outputs/dashboard/index.html
outputs/deploy_inference/result_video.mp4
```

## Open-Cohort Lifecycle Demo

To verify the identity-maintenance loop rather than only single-pass inference:

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/run_open_cohort_lifecycle_demo.ps1
```

This runs initial inference with only `F001-F003` registered, detects `F004` as
unknown, stages it as a reviewed new identity in the demo, rebuilds the gallery,
refreshes the deployment bundle, runs inference again, and evaluates an
open-cohort event protocol where active known fish are accepted, a new fish is
routed to enrollment, and a retired fish is routed to review instead of being
accepted as active. It then calibrates conformal prediction sets on active
known identities and evaluates whether risk control prevents unsafe automatic
acceptance. It writes:

```text
outputs/closed_loop_validation/continual_closed_loop_report.md
outputs/identity_memory/identity_memory_summary.md
outputs/identity_memory_dashboard/index.html
outputs/morphometric_fusion_effect_eval/morphometric_fusion_report.md
outputs/morphometric_ambiguity_challenge_eval/morphometric_ambiguity_challenge_report.md
outputs/open_cohort_event_eval/open_cohort_event_report.md
outputs/conformal_open_cohort_event_eval/conformal_open_cohort_event_report.md
outputs/open_set_risk_calibration_eval/open_set_risk_calibration_report.md
outputs/online_bayesian_filter_eval/online_bayesian_filter_report.md
outputs/nonparametric_open_cohort_eval/nonparametric_open_cohort_report.md
outputs/longitudinal_growth_adaptation_eval/longitudinal_growth_adaptation_report.md
outputs/video_identity_maintenance_eval/video_identity_maintenance_report.md
outputs/video_identity_maintenance_event_eval/video_identity_maintenance_report.md
outputs/active_sampling_closed_loop_eval/active_sampling_closed_loop_report.md
outputs/open_cohort_study_validation/open_cohort_study_report.md
outputs/open_cohort_collection_plan/open_cohort_collection_plan.md
outputs/research_evidence_matrix/research_evidence_matrix.md
outputs/manuscript_claim_gate/manuscript_claim_gate.md
docs/OPEN_COHORT_GOAL_AUDIT.md
```

## Real Dataset Format

Use this structure:

```text
data/your_dataset/
  images/
    frame_000001.jpg
  annotations/
    frame_000001.json
  reference_crops/
    F001/
    F002/
```

Annotation example:

```json
{
  "image": "frame_000001.jpg",
  "camera_id": "c1",
  "frame_id": 1,
  "instances": [
    {
      "fish_id": "F001",
      "bbox_xyxy": [120, 80, 460, 210],
      "length_keypoints": [[130, 145], [450, 145]],
      "width_keypoints": [[290, 100], [290, 195]],
      "geometry": {
        "total_length_cm": 20.1,
        "body_length_cm": 17.3,
        "body_height_cm": 8.2,
        "caudal_peduncle_length_cm": 2.8,
        "caudal_peduncle_height_cm": 3.0,
        "eye_diameter_cm": 1.3,
        "width_cm": 8.2
      }
    }
  ]
}
```

Required fields for the current pipeline are `bbox_xyxy`, length/width
keypoints or cm values, and a verified `fish_id` for training/reference crops.
The formal measurement backend can additionally provide mask, depth, stereo,
and richer geometry fields.

Initialize this structure automatically:

```powershell
python scripts/00_init_dataset_template.py --dataset data/your_dataset
```

Before training or deployment, run the validator:

```powershell
python scripts/20_validate_dataset.py --dataset data/your_dataset --output outputs/your_dataset_validation.json
```

The validation report checks:

- missing image or annotation files;
- invalid boxes or missing length/width keypoints;
- per-ID image counts and camera coverage;
- train/query/gallery split coverage;
- whether every query identity has gallery positives;
- whether enough IDs are present for ReID training;
- measurement geometry completeness;
- whether reference crops exist for deployment/gallery building.

Use these readiness flags:

```text
deployment_ready
reid_training_ready
measurement_training_ready
```

If `reid_training_ready` is false, fix the ID coverage before running
CADL/CLIP-ReID training. If `deployment_ready` is false, add or rebuild
`reference_crops/`.

## Real Open-Cohort Study Format

For the upgraded open-cohort/longitudinal claim, the basic dataset above is not
enough. Real study data must also include capture-session metadata, fish
entry/exit events, tracklets, and dates. Create a stricter template with:

```powershell
python scripts/79_plan_open_cohort_collection.py --output outputs/open_cohort_collection_plan
```

This planning script writes a prospective capture schedule, cohort-event plan,
annotation workload estimate, and protocol split plan for fixed-cohort,
future-month, camera-held-out, unseen-identity, open-cohort event, and active
re-imaging experiments. It is a planning artifact, not performance evidence.

Then create the real-data folder structure with:

```powershell
python scripts/77_init_open_cohort_study_template.py --dataset data/your_open_cohort_study
```

If the measurement project folder is large and you are not sure which subfolder
contains usable COCO/RTMDet annotations, masks, videos, or weights, scan it
first:

```powershell
python scripts/82_discover_measurement_assets.py `
  --root "path/to/measurement_project" `
  --output outputs/measurement_asset_discovery
```

The discovery report lists COCO candidates, segmentation/mask folders, videos,
weights, fish-related configs, and ready-to-edit import commands. It does not
turn category labels into true identities; stable individual IDs still require
filename/folder metadata, manual review, or a real identity annotation pass.

If the available measurement data is already in COCO/RTMDet instance format,
convert it directly into the open-cohort schema with:

```powershell
python scripts/81_import_coco_to_open_cohort.py `
  --coco-json path/to/instances_train.json `
  --image-root path/to/images `
  --output data/imported_open_cohort `
  --identity-regex "fish_(?P<id>[0-9A-Za-z]+)" `
  --session-id S001 --date 2026-01-01 --tank-id T01 --camera-id c1
```

When COCO polygon segmentation is present, the importer preserves the raw
segmentation and adds mask-derived geometry: mask area, mask bbox, centroid,
major/minor axis lengths, orientation, and PCA-derived length/width keypoints.
Those fields support the anatomy-canonicalized identity-field direction better
than bbox-only proxies.

Validate that the imported masks really produced usable measurement geometry:

```powershell
python scripts/83_validate_mask_geometry_import.py `
  --dataset data/imported_open_cohort `
  --output-dir outputs/mask_geometry_validation
```

This report checks segmentation coverage, mask-derived axes, length/width
keypoint coverage, and whether the imported IDs are only pseudo/category labels.
It is a measurement-geometry gate, not proof of biological individual identity.

If no true individual-ID pattern is available, use `--id-mode category`,
`--id-mode image`, or `--id-mode annotation` only for pipeline debugging. Those
pseudo IDs are not biological identity evidence and must not be used for real
open-cohort performance claims.

After adding images, annotations, sessions, and cohort events, validate whether
the data can support real open-cohort and longitudinal claims:

```powershell
python scripts/78_validate_open_cohort_study.py --dataset data/your_open_cohort_study --output outputs/open_cohort_study_validation/open_cohort_study_report.json
```

The validator reports three separate gates:

```text
open_cohort_protocol_ready
longitudinal_ready
strong_paper_ready
```

Do not claim real new/retired identity handling unless
`open_cohort_protocol_ready` is true. Do not claim real month-scale growth or
appearance-drift validation unless `longitudinal_ready` is true.

## Production-Style Flow

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_all.ps1 -Dataset data/your_dataset
powershell -ExecutionPolicy Bypass -File scripts/export_deploy.ps1
powershell -ExecutionPolicy Bypass -File scripts/infer_deploy.ps1 -Dataset data/your_dataset
```

## Unlabelled Image or Video Inference

For deployment data that has no training annotations, first create a standard
inference-input folder:

```powershell
python scripts/45_prepare_inference_inputs.py --video path/to/video.mp4 --output data/inference_inputs --camera-id c1 --every 5 --overwrite
```

or:

```powershell
python scripts/45_prepare_inference_inputs.py --image-dir path/to/images --output data/inference_inputs --camera-id c1 --overwrite
```

This creates:

```text
data/inference_inputs/
  images/
  inference_input_manifest.json
```

The joint pipeline still needs detections and measurements. Use one of these
two production paths:

- provide `deploy_bundle/measurement_backend.json` with a production detector,
  keypoint, mask, depth, or geometry backend;
- provide external per-image measurement JSON results through the
  `external_json` measurement backend.

To attach external measurement JSON results to a deployment bundle:

```powershell
python scripts/46_prepare_external_measurement_json.py --inference-dataset data/inference_inputs --bundle deploy_bundle --external-results path/to/measurement_json --overwrite
```

For integration tests using an already annotated dataset, the same tool can
derive external-style measurement JSON from source annotations:

```powershell
python scripts/46_prepare_external_measurement_json.py --inference-dataset data/inference_inputs --bundle deploy_bundle --source-annotations data/your_dataset/annotations --overwrite
```

Then run:

```powershell
python scripts/13_infer_deployment.py --dataset data/inference_inputs --bundle deploy_bundle --output outputs/production_inference
```

Audit production inference quality:

```powershell
python scripts/47_audit_production_inference.py --results outputs/production_inference/results --output outputs/production_inference_audit
```

The audit flags low-confidence ReID results, unknown fish, same-frame duplicate
IDs, missing geometry, and unstable length/width measurements. Review
`outputs/production_inference_audit/production_inference_audit.md` before
accepting a run into the identity memory.

Run the deployment preflight gate:

```powershell
python scripts/48_preflight_deployment.py --dataset data/your_dataset --bundle deploy_bundle --results outputs/production_inference/results --output outputs/deployment_preflight
```

The preflight aggregates project readiness, dataset validation, deployment
bundle integrity, gallery content, and production inference audit into one
pass/review/fail report.

## Build a Portable Package

To move the project to another machine, build a clean package instead of copying
the working folder with old outputs:

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/build_portable_release.ps1
```

The package is written to:

```text
dist/industrial_fish_measurement_reid_portable/
```

By default it contains code, configs, runtime adapters, scripts, and
documentation, but excludes generated outputs, deployment bundles, cached files,
and large checkpoints. Optional switches are available:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_portable_release.ps1 -IncludeDemoData
powershell -ExecutionPolicy Bypass -File scripts/build_portable_release.ps1 -IncludeGeneratedModels
powershell -ExecutionPolicy Bypass -File scripts/build_portable_release.ps1 -IncludeCadlWeights
```

Run the portable smoke test before copying the package:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/smoke_test_portable_release.ps1 -PackagePath dist/industrial_fish_measurement_reid_portable
```

The smoke test runs the open-cohort lifecycle inside the copied package and
checks that the unknown fish is enrolled, the gallery is refreshed, and the
second inference pass has zero remaining unknown observations.

`infer_deploy.ps1` now also exports a SQLite database, static dashboard, and
result video.

## CADL/CLIP-ReID Training Hook

The formal CADL/CLIP-ReID config is included at:

```text
configs/cadl_clipreid/cadl_clipreid_market.yml
configs/cadl_clipreid/cadl_clipreid_market_token_select.yml
runtime/cadl_clipreid_runtime.py
```

Prepare the FastReID/CADL training set and command manifest:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_cadl_clipreid.ps1 -Dataset data/your_dataset
```

After the real FastReID/CADL recipe and weights are configured, add `-Run` to
start training:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_cadl_clipreid.ps1 -Dataset data/your_dataset -Run
```

To build a deployable CADL gallery from a runtime feature extractor:

```powershell
python scripts/15_build_cadl_gallery.py --reference-root data/your_dataset/reference_crops --backend-module models/cadl_clipreid/cadl_runtime.py --output models/cadl_gallery.json --checkpoint-path models/cadl_clipreid/model.pth
```

Place a `reid_backend.json` in `deploy_bundle/` following
`configs/reid_backend.template.json` to use the CADL backend at inference time.
The helper below copies the runtime, config, checkpoint, gallery, and backend
manifest into `deploy_bundle/`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/16_prepare_cadl_runtime_bundle.ps1 -Checkpoint models/cadl_clipreid/model_best.pth -Gallery models/cadl_clipreid/cadl_gallery.json
```

The final `model_best.pth` must come from real CADL/CLIP-ReID training; the
project does not create a trained checkpoint unless that training is run.

## Measurement Model Training Hook

Prepare detector/keypoint/geometry training data and command manifest:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_measurement_model.ps1 -Dataset data/your_dataset
```

After the production measurement trainer is installed, use `-Run`. Place a
`measurement_backend.json` in `deploy_bundle/` following
`configs/measurement_backend.template.json` to use the production backend.

The measurement adapter accepts either a Python runtime module or externally
generated per-image measurement JSON files. This is the bridge for the original
stereo/depth/keypoint measurement project.

## New-Identity Enrollment and Continual Update

Unknown fish crops are saved to:

```text
outputs/deploy_inference/open_set_inbox/
```

Enroll a reviewed new individual:

```powershell
python scripts/04_enroll_new_identity.py --run outputs/deploy_inference --dataset data/your_dataset --new-id F_NEW_001
python scripts/05_create_continual_job.py --run outputs/deploy_inference --dataset data/your_dataset
powershell -ExecutionPolicy Bypass -File scripts/run_continual_update.ps1 -RunDir outputs/deploy_inference -Dataset data/your_dataset
```

The update script rebuilds the deployable gallery immediately and can also
prepare the next CADL/CLIP-ReID training plan.

Calibrate the open-set ReID threshold after rebuilding a gallery:

```powershell
python scripts/49_calibrate_reid_threshold.py --gallery deploy_bundle/reid_gallery.json --reference-root data/your_dataset/reference_crops --output outputs/reid_threshold_calibration
```

After reviewing the report, apply the calibrated threshold:

```powershell
python scripts/49_calibrate_reid_threshold.py --gallery deploy_bundle/reid_gallery.json --reference-root data/your_dataset/reference_crops --output outputs/reid_threshold_calibration --apply-to-gallery
```

The calibration estimates same-ID and impostor score distributions from the
current fish cohort, then selects a threshold for unknown rejection. This is
important after new-fish enrollment or camera-condition changes.

Calibrate conformal identity risk control from labelled or reviewed inference
results:

```powershell
python scripts/50_calibrate_conformal_identity.py --results outputs/deploy_inference_after_continual/results --output outputs/conformal_identity_calibration --alpha 0.05
```

Apply the calibration to produce prediction sets and actions:

```powershell
python scripts/51_apply_conformal_identity.py --results outputs/production_inference/results --calibration outputs/conformal_identity_calibration/conformal_identity_calibration.json --bundle deploy_bundle --output outputs/conformal_identity_decisions
```

The output is no longer only a single ID. Each observation receives a
conformal prediction set plus one of the operational actions:
`auto_accept`, `manual_review`, `enroll_or_review_new_identity`, or
`recapture`.

Build morphometric identity priors from the long-term profile table:

```powershell
python scripts/52_build_morphometric_identity_priors.py --profiles outputs/identity_profiles_after_continual/identity_profiles.json --output outputs/morphometric_identity_priors
```

Fuse visual ReID scores with morphometric priors to obtain a Bayesian posterior
over known identities:

```powershell
python scripts/53_apply_bayesian_identity_fusion.py --results outputs/production_inference/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --bundle deploy_bundle --output outputs/bayesian_identity_decisions
```

This produces `bayesian_posterior`, `bayesian_top_id`,
`bayesian_top_posterior`, and `bayesian_action` for each observation. It is the
first engineering layer for treating identity as a latent state conditioned on
both visual texture and individual morphometric history.

Evaluate whether morphometric priors actually sharpen or change the identity
posterior:

```powershell
python scripts/70_evaluate_morphometric_fusion_effect.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_fusion_effect_eval
python scripts/71_evaluate_morphometric_ambiguity_challenge.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_ambiguity_challenge_eval
```

This compares raw visual top-1, visual+identity-frequency posterior with
`morphometric_weight=0`, and full visual+morphometric posterior. It reports
Rank-1 accuracy, posterior margin gain, entropy reduction, top-1 corrections,
and harms. The report is a diagnostic for whether measurement history affects
identity inference; it is not a replacement for a real multi-month growth
study.

`71_evaluate_morphometric_ambiguity_challenge.py` is a controlled stress test:
it creates near-tie visual impostor cases and checks whether morphometric history
can recover the correct identity posterior. Treat it as mechanism evidence, not
as deployment accuracy.

Aggregate per-frame Bayesian decisions into tracklet-level identity posteriors:

```powershell
python scripts/54_build_tracklet_identity_posterior.py --results outputs/bayesian_identity_decisions/results --output outputs/tracklet_identity_posteriors
```

The tracklet layer writes `tracklet_identity_posteriors.csv`,
`tracklet_identity_summary.json`, and enriched result JSON files containing
`tracklet_top_id`, `tracklet_top_posterior`, and `tracklet_action`. If the input
instances already contain `tracklet_id`, those IDs are used. Otherwise, the
script builds lightweight same-camera tracklets from adjacent-frame bounding box
overlap and center distance. This is the bridge from crop-level ReID to
video-level identity maintenance.

Evaluate an open-set holdout protocol by removing one or more identities from
the enrollment gallery and testing whether those fish are rejected as unknown:

```powershell
python scripts/55_evaluate_open_set_holdout.py --dataset data/demo_dataset --output outputs/open_set_holdout_eval
```

The report includes known-ID Rank-1 accuracy, unknown recall,
unknown false-accept rate, operational accuracy, and score separation between
enrolled and held-out fish. This protocol is the lightweight benchmark for
showing that the system is not only a fixed closed-set classifier.

Evaluate a full open-cohort event protocol with active, new, and retired
identity states:

```powershell
python scripts/67_evaluate_open_cohort_events.py --dataset data/demo_dataset --output outputs/open_cohort_event_eval
```

By default the demo uses the manifest-defined new identity and retires one
previously known identity. The active gallery excludes both. The report gives
active-ID accuracy, new-identity unknown recall, retired-identity review
recall, retired false-accept rate, and operational accuracy. This is the
minimal executable check for open-cohort maintenance: an identity can enter the
system, leave the active cohort, and still be handled safely at inference time.

To retire IDs from an existing gallery without mutating the original file:

```powershell
python scripts/66_retire_identity_from_gallery.py --gallery deploy_bundle/reid_gallery.json --retire-id F002 --output outputs/retirement_demo/reid_gallery_active_only.json
```

Evaluate conformal risk control on the open-cohort event output:

```powershell
python scripts/68_evaluate_conformal_open_cohort_events.py --event-output outputs/open_cohort_event_eval --output outputs/conformal_open_cohort_event_eval --alpha 0.05
```

This calibrates the conformal score threshold from active known identities only,
then evaluates whether active fish are either safely accepted or reviewed, while
new and retired fish are not automatically accepted as active IDs. The primary
safety metric is `unsafe_auto_accept_rate`.

Evaluate open-set risk calibration and rejection metrics:

```powershell
python scripts/75_evaluate_open_set_risk_calibration.py --event-output outputs/open_cohort_event_eval --conformal-output outputs/conformal_open_cohort_event_eval --output outputs/open_set_risk_calibration_eval
```

This reports active identity ECE/Brier, knownness Brier, unknown AUROC,
open-set FPR@95TPR, average conformal set size, and review rate. These are the
calibration and risk-control checks that should accompany open-cohort identity
maintenance claims instead of relying only on Rank-1/mAP.

Evaluate online Bayesian identity-state filtering on the same open-cohort event
stream:

```powershell
python scripts/74_evaluate_online_bayesian_identity_filter.py --results outputs/open_cohort_event_eval/inference/results --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/online_bayesian_filter_eval
```

This is the executable layer for `p(z_t | o_t, H_{t-1})`: observations are
processed in frame order, active identity states are updated after safe
auto-acceptance, and new or retired identities are routed away from unsafe
active-ID acceptance. The report gives active auto-accept accuracy, non-active
safe-routing rate, unsafe auto-accept rate, posterior margin, and state-update
counts.

Evaluate nonparametric new-identity posterior inference:

```powershell
python scripts/80_evaluate_nonparametric_open_cohort.py --results outputs/open_cohort_event_eval/inference/results --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/nonparametric_open_cohort_eval
```

This adds an explicit Dirichlet-process-style `NEW` posterior state controlled
by concentration parameter `alpha`. The alpha-sensitivity table reports safe
action rate, unsafe auto-acceptance, active auto-accept accuracy, new-fish
detection, retired-ID safe routing, and review/enrollment burden.

Evaluate longitudinal growth and appearance-drift stress:

```powershell
python scripts/76_evaluate_longitudinal_growth_adaptation.py --results outputs/open_cohort_event_eval/inference/results --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/longitudinal_growth_adaptation_eval
```

This simulates gradual body-size growth and visual-score drift on the executable
open-cohort event stream, then compares static identity states with online
updated identity states under a visual/posterior risk gate. It is a stress test
for long-term identity-maintenance mechanics, not a substitute for real
multi-month farm validation.

Evaluate the isolated contribution of measurement-derived morphometric priors:

```powershell
python scripts/70_evaluate_morphometric_fusion_effect.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_fusion_effect_eval
python scripts/71_evaluate_morphometric_ambiguity_challenge.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_ambiguity_challenge_eval
```

This is the diagnostic that checks whether length, body height, and related
geometry sharpen the identity posterior or correct visual ambiguity.
The ambiguity challenge deliberately injects visually ambiguous top-1 impostors
to test whether measurement history can recover the correct identity.

Evaluate video-level identity maintenance from the tracklet posterior output:

```powershell
python scripts/69_evaluate_video_identity_maintenance.py --results outputs/tracklet_identity_posteriors/results --output outputs/video_identity_maintenance_eval --prediction-mode tracklet --fps 12
python scripts/69_evaluate_video_identity_maintenance.py --results outputs/open_cohort_event_eval/inference/results --output outputs/video_identity_maintenance_event_eval --prediction-mode raw --fps 12 --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json
```

This converts crop/frame decisions into identity-maintenance metrics including
IDF1, identity switches per hour, per-day identity continuity, tracklet majority
accuracy, new identity discovery purity/recall when an event protocol is
supplied, and review burden. These metrics are the system-level checks for the
open-cohort direction and should be reported alongside, not replaced by,
crop-level Rank-1/mAP.

`72_generate_research_evidence_matrix.py` collects the upgraded claims into a
claim-to-experiment matrix. It separates verified outputs from scope boundaries
so the paper narrative does not overclaim beyond available evidence.
`85_generate_manuscript_claim_gate.py` turns that evidence matrix into
manuscript-safe wording: allowed claims, blocked claims, forbidden wording, and
the exact real-data gates required before claiming farm-scale open-cohort or
longitudinal validation.
`docs/OPEN_COHORT_GOAL_AUDIT.md` maps the original open-cohort research target
to implemented scripts, output evidence, verification commands, and remaining
real-data gaps.

Generate the evidence matrix directly:

```powershell
python scripts/72_generate_research_evidence_matrix.py --output outputs/research_evidence_matrix
python scripts/85_generate_manuscript_claim_gate.py --output outputs/manuscript_claim_gate
```

Build and evaluate a probabilistic vMF identity head:

```powershell
python scripts/56_build_vmf_identity_model.py --reference-root data/demo_dataset/reference_crops --output models/vmf_identity_model.json
python scripts/57_evaluate_vmf_open_set_holdout.py --dataset data/demo_dataset --output outputs/vmf_open_set_holdout_eval
```

The vMF head represents each fish by a mean direction and concentration on the
normalized feature hypersphere, then reports posterior probabilities rather than
only a nearest-prototype score. This is the first experimental step toward the
probabilistic identity model described by the AquaID-Bayes direction.

Export an anatomy-canonicalized dataset and compare raw vs canonical identity
inputs under the same open-set holdout protocol:

```powershell
python scripts/58_export_canonical_dataset.py --dataset data/demo_dataset --output outputs/canonical_dataset --overwrite
python scripts/59_evaluate_canonicalization_open_set.py --dataset data/demo_dataset --output outputs/canonicalization_open_set_eval
python scripts/65_evaluate_identity_field_open_set.py --dataset data/demo_dataset --output outputs/identity_field_open_set_eval --threshold 0.50
```

The canonicalization step uses fish length keypoints and body-width keypoints
to affine-normalize each instance into a head-tail/body-width coordinate frame.
The evaluation then runs both prototype matching and the vMF identity head on
raw images and canonicalized images. This is the minimal runnable validation for
the anatomy-normalized identity-field direction; stronger claims require real
pose/segmentation quality checks and larger datasets.

`65_evaluate_identity_field_open_set.py` goes one step further: it builds a
canonical body-surface texture field `A_i(u,v)` for each enrolled fish and
matches each query canonical observation against those identity fields. This is
the current executable prototype for moving from K-class crop classification to
an anatomical identity-field model.

Build a confusion-driven active sampling plan:

```powershell
python scripts/60_build_active_sampling_plan.py --gallery deploy_bundle/reid_gallery.json --profiles outputs/identity_profiles_after_continual/identity_profiles.json --results-dir outputs/bayesian_identity_decisions/results --tracklet-csv outputs/tracklet_identity_posteriors/tracklet_identity_posteriors.csv --output outputs/active_sampling_plan
```

The planner ranks identity pairs by visual similarity, morphometric overlap,
top-k ambiguity, tracklet ambiguity, and data coverage. It writes a CSV/JSON/MD
plan describing which pairs should be manually confirmed, re-imaged, or given
additional reference crops. This is the first active-sensing layer: persistent
confusion becomes a data-collection policy rather than only a training loss.

Evaluate that policy as a controlled re-imaging simulation:

```powershell
python scripts/73_evaluate_active_sampling_closed_loop.py --dataset data/demo_dataset --active-plan outputs/active_sampling_plan/active_sampling_plan.json --output outputs/active_sampling_closed_loop_eval
```

The script builds a deliberately sparse reference gallery, augments the active
plan's target identities with additional reference crops from the existing
dataset, and compares it with a same-budget non-target control gallery. It
reports Rank-1 accuracy, review rate, score margin, and target-pair margin
changes. This proves the active-sampling software loop is executable; it is not
a prospective farm re-imaging trial.

Benchmark replaceable identity encoders under the same open-set protocol:

```powershell
python scripts/61_evaluate_encoder_open_set.py --dataset data/demo_dataset --output outputs/encoder_open_set_eval --encoder hsv --encoder color_texture
python scripts/62_check_dinov2_encoder.py --dataset data/demo_dataset --output outputs/dinov2_encoder_check
python scripts/63_train_fish_ssl_encoder.py --dataset data/demo_dataset --output models/fish_ssl_encoder --epochs 1 --canonicalize --overwrite
python scripts/61_evaluate_encoder_open_set.py --dataset data/demo_dataset --output outputs/fish_ssl_encoder_eval --encoder "fish_ssl:models/fish_ssl_encoder/fish_ssl_encoder.pt" --threshold 0.99
```

`hsv` is the current lightweight prototype baseline. `color_texture` adds Lab
histograms, local binary pattern texture, gradient orientation, and color
moments, so it is closer to a fish-surface texture descriptor. The same script
can run `--encoder dinov2_vits14` when PyTorch Hub weights are available. This
makes CLIP-style features replaceable and creates the protocol hook for future
DINOv2, MAE, or fish-video self-supervised encoders.

Use `62_check_dinov2_encoder.py` before running DINOv2 experiments. The default
command only checks PyTorch, CUDA, the PyTorch Hub cache, and dataset samples;
it does not download weights. Add `--load-model` to instantiate DINOv2, and add
`--run-benchmark` when the model is cached or downloading through PyTorch Hub is
acceptable:

```powershell
python scripts/62_check_dinov2_encoder.py --dataset data/demo_dataset --output outputs/dinov2_encoder_check --load-model
python scripts/62_check_dinov2_encoder.py --dataset data/demo_dataset --output outputs/dinov2_encoder_check --run-benchmark
```

For domain self-supervised pretraining, `63_train_fish_ssl_encoder.py` trains a
small masked-reconstruction fish encoder on raw or anatomy-canonicalized fish
crops. This is a runnable local hook for the MAE/DINO direction; replace it with
a full-scale fish-video SSL recipe when enough unlabelled video is available.
The resulting checkpoint can be evaluated with the same open-set protocol using
the `fish_ssl:<checkpoint>` encoder syntax.

Profile-driven update from the observation table:

```powershell
python scripts/36_build_identity_profiles.py --observations outputs/identity_observations/identity_measurement_observations.csv --output outputs/identity_profiles
python scripts/39_create_review_decisions_template.py --unknown-queue outputs/identity_profiles/unknown_enrollment_queue.csv --output outputs/identity_profiles/review_decisions.csv
```

Review `review_decisions.csv` manually. For each accepted new fish, set:

```text
decision=enroll_new
new_id=F_NEW_001
```

Then stage the reviewed update:

```powershell
python scripts/37_stage_profile_continual_update.py --profiles-dir outputs/identity_profiles --dataset data/your_dataset --run-dir outputs/deploy_inference --review-decisions outputs/identity_profiles/review_decisions.csv
powershell -ExecutionPolicy Bypass -File scripts/run_continual_update.ps1 -RunDir outputs/deploy_inference -Dataset data/your_dataset
```

For the built-in demo only, `--use-source-fish-id-for-demo` can use the hidden
annotation ID to simulate a reviewed new-fish decision. Do not use that flag for
real deployment. The lifecycle demo instead writes a demo `review_decisions.csv`
with `--demo-autofill-source-id` so the review hand-off remains explicit.

After applying a continual update, refresh the deployment bundle and validate
the closed loop:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_continual_update.ps1 -RunDir outputs/deploy_inference -Dataset data/your_dataset -Bundle deploy_bundle
python scripts/13_infer_deployment.py --dataset data/your_dataset --bundle deploy_bundle --output outputs/deploy_inference_after_continual
python scripts/35_export_identity_observations.py --results outputs/deploy_inference_after_continual/results --output outputs/identity_observations_after_continual
python scripts/38_validate_continual_closed_loop.py
```

The validation report is written to
`outputs/closed_loop_validation/continual_closed_loop_report.md`.
The long-term fish identity memory is written to
`outputs/identity_memory/identity_memory.json` and summarized in
`outputs/identity_memory/identity_memory_summary.md`.
The static identity-memory dashboard is written to
`outputs/identity_memory_dashboard/index.html`.

## Video, Stereo, Database, and Dashboard

Video to image dataset:

```powershell
python scripts/30_prepare_video_dataset.py --video input.mp4 --output data/video_dataset --every 2 --camera-id c1
```

Stereo pair synchronization:

```powershell
python scripts/31_sync_stereo_pairs.py --left-dir data/left/images --right-dir data/right/images --output outputs/stereo_pairs.json
```

Result database and dashboard:

```powershell
python scripts/32_results_to_sqlite.py --results outputs/deploy_inference/results --db outputs/fish_observations.sqlite
python scripts/35_export_identity_observations.py --results outputs/deploy_inference/results --output outputs/identity_observations
python scripts/36_build_identity_profiles.py --observations outputs/identity_observations/identity_measurement_observations.csv --output outputs/identity_profiles
python scripts/33_export_static_dashboard.py --run-dir outputs/deploy_inference --output outputs/dashboard
python scripts/34_render_result_video.py --frames outputs/deploy_inference/visualizations --output outputs/deploy_inference/result_video.mp4
```

The identity-observation export is the main hand-off table for long-term
fish records. It combines ReID identity, confidence, crop path, frame/camera
metadata, bounding boxes, and measurement traits including total length, body
length, body height, caudal-peduncle length, caudal-peduncle height, eye
diameter, and width. See `docs/MEASUREMENT_IDENTITY_OBSERVATION_SCHEMA.md`.
The identity-profile export aggregates those observations into per-fish growth
summaries, unknown-fish enrollment queues, low-confidence review queues, and
high-quality old-identity samples for continual learning.

Full measurement-model showcase with CADL/ReID identity layer:

```powershell
python scripts/40_render_full_measurement_reid_demo.py
```

This command no longer edits the rendered measurement panels by default. The
clean integration path is source-level rendering: attach the ReID result to each
measurement instance as `reid_id`/`display_id` before calling the measurement
plot stage, and the original black geometric-property panel will display that
identity directly. The legacy pixel-level replacement mode is available only
with `--allow-postprocess-id-replacement` and should not be used for final demos.

## Project Status

See `CAPABILITY_STATUS.md` for the precise boundary between the runnable
engineering package and the final deep-model weights that still need to be
copied in.

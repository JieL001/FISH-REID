# START HERE

This folder is a standalone fish detection-measurement + ReID engineering
project. Copy it to another machine, install the requirements, place a dataset
under `data/`, and run the scripts from inside this folder.

## One Command

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/run_full_project.ps1
```

This prepares a dataset, exports training formats, builds the current
self-contained ReID/measurement models, exports `deploy_bundle/`, runs
inference, exports the identity-measurement observation table, writes a SQLite
database, renders a result video, and exports a static dashboard.

## Open-Cohort Lifecycle Demo

Use this command to verify the full open-cohort loop: initial known-cohort
inference, unknown-fish queueing, reviewed new-ID staging, continual gallery
update, deployment-bundle refresh, second inference, before/after validation,
an active/new/retired identity event check, and conformal risk-control
evaluation.

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/run_open_cohort_lifecycle_demo.ps1
```

The final report is:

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

## Production-Style Commands

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/train_all.ps1 -Dataset data/your_dataset
powershell -ExecutionPolicy Bypass -File scripts/export_deploy.ps1
powershell -ExecutionPolicy Bypass -File scripts/infer_deploy.ps1 -Dataset data/your_dataset
```

For unlabelled production images or video, first convert the source into the
standard inference-input folder:

```powershell
python scripts/45_prepare_inference_inputs.py --video path/to/video.mp4 --output data/inference_inputs --camera-id c1 --every 5 --overwrite
python scripts/45_prepare_inference_inputs.py --image-dir path/to/images --output data/inference_inputs --camera-id c1 --overwrite
```

Then run joint inference with a deployment bundle that contains either a
production measurement backend or external measurement JSON results.

External measurement JSON can be attached with:

```powershell
python scripts/46_prepare_external_measurement_json.py --inference-dataset data/inference_inputs --bundle deploy_bundle --external-results path/to/measurement_json --overwrite
```

After inference, audit the result quality:

```powershell
python scripts/47_audit_production_inference.py --results outputs/production_inference/results --output outputs/production_inference_audit
```

Before accepting a deployment run, execute the preflight gate:

```powershell
python scripts/48_preflight_deployment.py --dataset data/your_dataset --bundle deploy_bundle --results outputs/production_inference/results --output outputs/deployment_preflight
```

After gallery updates, calibrate the unknown-rejection threshold:

```powershell
python scripts/49_calibrate_reid_threshold.py --gallery deploy_bundle/reid_gallery.json --reference-root data/your_dataset/reference_crops --output outputs/reid_threshold_calibration
```

For risk-controlled identity decisions, calibrate and apply conformal sets:

```powershell
python scripts/50_calibrate_conformal_identity.py --results outputs/deploy_inference_after_continual/results --output outputs/conformal_identity_calibration --alpha 0.05
python scripts/51_apply_conformal_identity.py --results outputs/production_inference/results --calibration outputs/conformal_identity_calibration/conformal_identity_calibration.json --bundle deploy_bundle --output outputs/conformal_identity_decisions
```

For Bayesian identity fusion with measurement history:

```powershell
python scripts/52_build_morphometric_identity_priors.py --profiles outputs/identity_profiles_after_continual/identity_profiles.json --output outputs/morphometric_identity_priors
python scripts/53_apply_bayesian_identity_fusion.py --results outputs/production_inference/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --bundle deploy_bundle --output outputs/bayesian_identity_decisions
python scripts/70_evaluate_morphometric_fusion_effect.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_fusion_effect_eval
python scripts/71_evaluate_morphometric_ambiguity_challenge.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_ambiguity_challenge_eval
python scripts/54_build_tracklet_identity_posterior.py --results outputs/bayesian_identity_decisions/results --output outputs/tracklet_identity_posteriors
```

For an open-set holdout stress test:

```powershell
python scripts/55_evaluate_open_set_holdout.py --dataset data/demo_dataset --output outputs/open_set_holdout_eval
python scripts/57_evaluate_vmf_open_set_holdout.py --dataset data/demo_dataset --output outputs/vmf_open_set_holdout_eval
python scripts/59_evaluate_canonicalization_open_set.py --dataset data/demo_dataset --output outputs/canonicalization_open_set_eval
python scripts/65_evaluate_identity_field_open_set.py --dataset data/demo_dataset --output outputs/identity_field_open_set_eval --threshold 0.50
python scripts/67_evaluate_open_cohort_events.py --dataset data/demo_dataset --output outputs/open_cohort_event_eval
python scripts/68_evaluate_conformal_open_cohort_events.py --event-output outputs/open_cohort_event_eval --output outputs/conformal_open_cohort_event_eval --alpha 0.05
python scripts/75_evaluate_open_set_risk_calibration.py --event-output outputs/open_cohort_event_eval --conformal-output outputs/conformal_open_cohort_event_eval --output outputs/open_set_risk_calibration_eval
python scripts/74_evaluate_online_bayesian_identity_filter.py --results outputs/open_cohort_event_eval/inference/results --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/online_bayesian_filter_eval
python scripts/80_evaluate_nonparametric_open_cohort.py --results outputs/open_cohort_event_eval/inference/results --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/nonparametric_open_cohort_eval
python scripts/70_evaluate_morphometric_fusion_effect.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_fusion_effect_eval
python scripts/71_evaluate_morphometric_ambiguity_challenge.py --results outputs/bayesian_identity_decisions/results --priors outputs/morphometric_identity_priors/morphometric_identity_priors.json --output outputs/morphometric_ambiguity_challenge_eval
python scripts/69_evaluate_video_identity_maintenance.py --results outputs/tracklet_identity_posteriors/results --output outputs/video_identity_maintenance_eval --prediction-mode tracklet --fps 12
python scripts/69_evaluate_video_identity_maintenance.py --results outputs/open_cohort_event_eval/inference/results --output outputs/video_identity_maintenance_event_eval --prediction-mode raw --fps 12 --event-protocol outputs/open_cohort_event_eval/open_cohort_event_protocol.json
python scripts/60_build_active_sampling_plan.py --output outputs/active_sampling_plan
python scripts/73_evaluate_active_sampling_closed_loop.py --dataset data/demo_dataset --active-plan outputs/active_sampling_plan/active_sampling_plan.json --output outputs/active_sampling_closed_loop_eval
python scripts/61_evaluate_encoder_open_set.py --dataset data/demo_dataset --output outputs/encoder_open_set_eval --encoder hsv --encoder color_texture
python scripts/62_check_dinov2_encoder.py --dataset data/demo_dataset --output outputs/dinov2_encoder_check
python scripts/63_train_fish_ssl_encoder.py --dataset data/demo_dataset --output models/fish_ssl_encoder --epochs 1 --canonicalize --overwrite
python scripts/61_evaluate_encoder_open_set.py --dataset data/demo_dataset --output outputs/fish_ssl_encoder_eval --encoder "fish_ssl:models/fish_ssl_encoder/fish_ssl_encoder.pt" --threshold 0.99
python scripts/72_generate_research_evidence_matrix.py --output outputs/research_evidence_matrix
python scripts/85_generate_manuscript_claim_gate.py --output outputs/manuscript_claim_gate
python scripts/79_plan_open_cohort_collection.py --output outputs/open_cohort_collection_plan
python scripts/77_init_open_cohort_study_template.py --dataset data/your_open_cohort_study
python scripts/82_discover_measurement_assets.py --root path/to/measurement_project --output outputs/measurement_asset_discovery
python scripts/81_import_coco_to_open_cohort.py --coco-json path/to/instances_train.json --image-root path/to/images --output data/imported_open_cohort --identity-regex "fish_(?P<id>[0-9A-Za-z]+)"
python scripts/83_validate_mask_geometry_import.py --dataset data/imported_open_cohort --output-dir outputs/mask_geometry_validation
python scripts/78_validate_open_cohort_study.py --dataset data/your_open_cohort_study --output outputs/open_cohort_study_validation/open_cohort_study_report.json
```

`59_evaluate_canonicalization_open_set.py` first creates a canonicalized copy of
the dataset from length and width keypoints, then compares raw vs
anatomy-normalized inputs under prototype and vMF open-set identity heads.
`65_evaluate_identity_field_open_set.py` builds one canonical body-surface
texture field per enrolled fish and evaluates query identity by matching the
canonical observation against those fields. This is the executable prototype for
the anatomical identity-field direction.
`67_evaluate_open_cohort_events.py` checks the operational event layer:
currently active fish should be accepted, new fish should be routed to
enrollment, and retired fish should be routed to review rather than accepted as
active IDs.
`68_evaluate_conformal_open_cohort_events.py` calibrates prediction sets on
active known identities and measures unsafe automatic acceptance, review rate,
and safe-action rate across active, new, and retired events.
`75_evaluate_open_set_risk_calibration.py` adds calibration and rejection
metrics: active identity ECE/Brier, knownness Brier, unknown AUROC, open-set
FPR@95TPR, average conformal set size, and review rate.
`74_evaluate_online_bayesian_identity_filter.py` processes the open-cohort event
stream sequentially, updates active identity states after safe acceptance, and
routes new or retired identities to review/enrollment rather than forcing a
fixed class label.
`80_evaluate_nonparametric_open_cohort.py` adds an explicit
Dirichlet-process-style `NEW` posterior state and alpha sensitivity, so new
fish are represented as non-exhaustive identity inference rather than only a
hard threshold outcome.
`70_evaluate_morphometric_fusion_effect.py` compares visual-only identity
evidence with full visual+morphometric Bayesian fusion, reporting posterior
margin gain, entropy reduction, corrections, and harms.
`71_evaluate_morphometric_ambiguity_challenge.py` injects controlled near-tie
visual impostor cases and tests whether morphometric history recovers the
correct posterior. It is mechanism evidence, not deployment accuracy.
`69_evaluate_video_identity_maintenance.py` turns crop/frame predictions into
video-level identity-maintenance metrics: IDF1, identity switches per hour,
per-day continuity, tracklet majority accuracy, new identity discovery
purity/recall when an event protocol is supplied, and review burden.
`72_generate_research_evidence_matrix.py` maps each upgraded claim to the
experiment output that supports it and records missing evidence explicitly.
`85_generate_manuscript_claim_gate.py` converts that evidence into
manuscript-safe language, listing allowed claims, blocked claims, forbidden
wording, and the real-data gates required before claiming farm-scale
open-cohort or longitudinal validation.
`docs/OPEN_COHORT_GOAL_AUDIT.md` is the human-readable audit against the
open-cohort research target, including what is verified and what still requires
real longitudinal or cross-site data.
`77_init_open_cohort_study_template.py` and
`78_validate_open_cohort_study.py` are the real-data gate: they check whether a
new dataset has sessions, dates, tracklets, new/retired identity events,
morphometrics, and enough temporal span to support open-cohort or longitudinal
claims.
`82_discover_measurement_assets.py` scans an existing measurement/detection
project and reports COCO annotations, segmentation masks, videos, model weights,
and fish-related configs. Use it before import when the useful dataset location
inside an archived measurement project is unclear.
`81_import_coco_to_open_cohort.py` converts existing RTMDet/MMDetection
COCO-style instance annotations into this stricter schema. Use a real
`--identity-regex` whenever filenames or folders contain stable fish IDs; use
pseudo-ID modes only for pipeline debugging, not for biological identity claims.
If COCO polygon masks are available, the importer also preserves segmentation
and writes mask-derived area, centroid, major/minor axes, orientation, and
length/width keypoint proxies for downstream canonicalization.
`83_validate_mask_geometry_import.py` checks that those imported masks produced
usable measurement geometry and flags pseudo/category IDs so measurement demos
are not mistaken for real individual-ID evidence.
`79_plan_open_cohort_collection.py` is the prospective study-design tool. It
generates a capture schedule, event plan, annotation workload, and protocol
split plan before data collection so the next dataset can actually support
open-set, future-month, camera-held-out, new/retired, and active re-imaging
claims.
`60_build_active_sampling_plan.py` converts persistent pairwise ambiguity into
targeted re-imaging and manual-confirmation actions.
`73_evaluate_active_sampling_closed_loop.py` executes a controlled re-imaging
simulation by adding extra reference crops for the active-plan target pair and
comparing the result with a same-budget non-target control. It validates the
software loop, not a prospective farm intervention.
`61_evaluate_encoder_open_set.py` compares replaceable encoders under the same
holdout protocol, so CLIP/HSV-style baselines can be challenged by texture,
DINOv2, MAE, or future domain self-supervised encoders.
`62_check_dinov2_encoder.py` is optional. It checks whether the CUDA/PyTorch Hub
environment is ready for DINOv2 without forcing a model download. Use
`--load-model` or `--run-benchmark` only when you deliberately want to load the
DINOv2 weights.
`63_train_fish_ssl_encoder.py` trains a lightweight masked-reconstruction
fish-domain encoder. It is a runnable engineering hook for future MAE/DINO-style
fish-video pretraining, not a claim that the toy encoder is the final model.

## New Dataset Intake

Create a clean dataset skeleton:

```powershell
python scripts/00_init_dataset_template.py --dataset data/your_dataset
```

After placing images, annotations, and reference crops, validate before
training:

```powershell
python scripts/20_validate_dataset.py --dataset data/your_dataset --output outputs/your_dataset_validation.json
```

Do not start training until `errors` is empty and the report marks the required
stage as ready, for example `reid_training_ready: true` for ReID training.

## Portable Release

Build a clean folder for transfer to another computer:

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/build_portable_release.ps1
```

Verify the copied package can run independently:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/smoke_test_portable_release.ps1 -PackagePath dist/industrial_fish_measurement_reid_portable
```

## Deep Model Hooks

Prepare CADL/CLIP-ReID training data and command manifest:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_cadl_clipreid.ps1 -Dataset data/your_dataset
```

Prepare detection/keypoint/geometry measurement training data and command
manifest:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_measurement_model.ps1 -Dataset data/your_dataset
```

These scripts do not start heavy training unless `-Run` is explicitly used.

Formal CADL/CLIP-ReID config and runtime wrapper are already included:

```text
configs/cadl_clipreid/cadl_clipreid_market.yml
runtime/cadl_clipreid_runtime.py
scripts/16_prepare_cadl_runtime_bundle.ps1
```

## Outputs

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
```

## CUDA Environment

On a new GPU machine, create and verify the recommended conda environment first:

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/setup_cuda_env.ps1
powershell -ExecutionPolicy Bypass -File scripts/check_cuda_env.ps1
```

If `cadl_cuda121` already exists, the setup script will not overwrite it unless
`-Force` is used.

## More Details

See:

- `README.md`
- `CAPABILITY_STATUS.md`
- `docs/项目介绍文档.md`
- `docs/项目介绍文档.docx`

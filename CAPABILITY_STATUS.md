# Capability Status

This document states what the standalone folder can do today and where the real
deep-learning weights still need to be added.

## Already Standalone

The folder can be copied to another Windows machine with Python, NumPy, and
OpenCV, then run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_full_project.ps1
```

It currently supports:

- real dataset skeleton generation and pre-training validation;
- dataset preparation from the required annotation format;
- ReID crop export in FastReID/Market1501-style layout;
- detection and measurement label export in YOLO-pose-style layout;
- fish trait fields compatible with the measurement project, including total
  length, body length, body height, caudal-peduncle length,
  caudal-peduncle height, eye diameter, and width;
- a self-contained ReID prototype-gallery model;
- a self-contained keypoint measurement calibration model;
- deployment bundle export and deployment inference;
- unknown-fish routing to `open_set_inbox/`;
- manual new-identity enrollment and continual-job creation;
- continual-job application that rebuilds the deployable gallery;
- CADL/CLIP-ReID runtime backend adapter;
- production detector/keypoint/geometry measurement backend adapter;
- video frame extraction, stereo pair synchronization, result SQLite export,
  identity-measurement observation export, static dashboard export, and
  result-video rendering.
- unlabelled image/video conversion into the standard inference-input folder
  for production measurement-backend inference.
- profile-driven unknown review, new-identity staging, continual gallery update,
  deployment-bundle refresh, second-pass inference validation, lifelong identity
  memory export, and identity-memory dashboard rendering.
- open-cohort event validation where active known identities, new unenrolled
  identities, and retired identities are evaluated under different operational
  actions.
- conformal risk-control evaluation on open-cohort events, including
  prediction-set coverage, review rate, safe-action rate, and unsafe
  auto-acceptance rate.
- open-set risk calibration evaluation, including active identity ECE/Brier,
  knownness Brier, unknown AUROC, FPR@95TPR, conformal set size, and review
  ratio.
- online Bayesian identity-state filtering over open-cohort event streams,
  including active-state updates, posterior margins, and safe routing for new
  or retired identities.
- nonparametric open-cohort posterior evaluation, where a
  Dirichlet-process-style `NEW` identity state competes with active fish
  posteriors and alpha sensitivity is reported.
- longitudinal growth and visual-drift stress testing, comparing static
  identity states with online-updated identity states under a risk-gated
  auto-accept policy.
- morphometric-fusion effect evaluation, including posterior margin gain,
  entropy reduction, top-1 corrections, and harms from adding measurement
  history to visual identity evidence.
- controlled morphometric ambiguity challenge, where near-tie visual impostor
  cases test whether measurement history can recover deliberately confused
  identity posteriors.
- video-level identity-maintenance evaluation, including IDF1, identity
  switches per hour, per-day continuity, tracklet majority accuracy, and review
  burden, plus new identity discovery purity/recall when event labels are
  supplied.
- claim-to-evidence matrix generation, mapping the open-cohort research
  narrative to executable outputs and explicit scope boundaries.
- manuscript claim-gate generation, mapping executable evidence to allowed,
  conditional, and forbidden manuscript wording so prototype outputs are not
  overstated as real farm validation.
- prospective open-cohort collection planning, including capture schedule,
  new/retired identity event plan, annotation workload estimate, and protocol
  split design for future-month, camera-held-out, unseen-identity, open-cohort,
  and active re-imaging experiments.

## CUDA Environment Included

The portable project includes:

- `envs/cadl_cuda121.yml`
- `scripts/setup_cuda_env.ps1`
- `scripts/check_cuda_env.ps1`

Use them on a new GPU workstation before CADL/CLIP-ReID or measurement-model
training:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_cuda_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\check_cuda_env.ps1
```

## Deep Model Integration Points

The project now contains the integration points requested for the final system:

- `scripts/train_cadl_clipreid.ps1` prepares FastReID/CADL training data and
  writes the real training command manifest. It does not start heavy training
  unless `-Run` is used.
- `scripts/00_init_dataset_template.py` creates the required real-dataset
  folder structure and example annotation.
- `scripts/20_validate_dataset.py` reports dataset readiness for deployment,
  ReID training, and measurement training before expensive GPU jobs are run.
- `configs/cadl_clipreid/cadl_clipreid_market.yml` is the formal CADL/CLIP-ReID
  training configuration for the exported Market1501-style fish dataset.
- `runtime/cadl_clipreid_runtime.py` is the runtime feature extractor wrapper
  around FastReID `DefaultPredictor`.
- `scripts/16_prepare_cadl_runtime_bundle.ps1` packages the CADL runtime config,
  checkpoint, gallery, and `reid_backend.json` into `deploy_bundle/`.
- `scripts/train_measurement_model.ps1` prepares detector/keypoint/geometry
  training data and writes the real training command manifest. It does not start
  heavy training unless `-Run` is used.
- `src/fish_industrial/backends/reid_backend.py` provides the CADL/CLIP-ReID
  feature-extraction adapter and gallery builder.
- `src/fish_industrial/backends/measurement_backend.py` provides adapters for
  external measurement JSON output or a production Python measurement module.
- `scripts/35_export_identity_observations.py` exports the standard long-term
  identity-measurement observation table used by enrollment, growth records,
  and continual learning.
- `scripts/36_build_identity_profiles.py` builds per-fish growth summaries,
  unknown queues, review queues, and continual-learning candidates.
- `scripts/37_stage_profile_continual_update.py` converts reviewed profile
  queues into a continual-learning job.
- `scripts/38_validate_continual_closed_loop.py` validates before/after
  unknown-to-known behavior.
- `scripts/39_create_review_decisions_template.py` creates a human-review CSV
  for new identity enrollment.
- `scripts/43_build_identity_memory.py` builds the persistent identity memory.
- `scripts/44_export_identity_memory_dashboard.py` renders the identity-memory
  HTML dashboard.
- `scripts/45_prepare_inference_inputs.py` converts real videos or image
  folders into standard unlabelled inference inputs.
- `scripts/46_prepare_external_measurement_json.py` attaches external
  detector/measurement JSON results to a deployment bundle for unlabelled
  production inference.
- `scripts/47_audit_production_inference.py` audits production inference for
  unknown IDs, low confidence, duplicate same-frame IDs, missing geometry, and
  unstable size measurements.
- `scripts/48_preflight_deployment.py` aggregates project readiness, dataset
  validation, deployment-bundle integrity, gallery content, and inference QA
  into a single deployment preflight report.
- `scripts/49_calibrate_reid_threshold.py` calibrates the ReID unknown-rejection
  threshold from same-ID and impostor reference-crop score distributions.
- `scripts/50_calibrate_conformal_identity.py` calibrates conformal identity
  prediction sets from reviewed inference results.
- `scripts/51_apply_conformal_identity.py` converts single-ID ReID outputs into
  risk-controlled prediction sets and operational actions.
- `scripts/52_build_morphometric_identity_priors.py` builds per-identity
  morphometric priors from long-term profile statistics.
- `scripts/53_apply_bayesian_identity_fusion.py` fuses visual top-k ReID scores
  with morphometric priors to produce Bayesian identity posteriors and actions.
- `scripts/70_evaluate_morphometric_fusion_effect.py` isolates the contribution
  of measurement history by comparing raw visual top-1, visual+identity-prior
  posterior with morphometric weight set to zero, and full visual+morphometric
  posterior.
- `scripts/71_evaluate_morphometric_ambiguity_challenge.py` runs a controlled
  stress test in which visual scores are made deliberately ambiguous and
  morphometric priors are tested for recovery vs harm.
- `scripts/54_build_tracklet_identity_posterior.py` aggregates per-frame
  Bayesian identity evidence into tracklet-level posteriors, identity-switch
  counts, and review actions.
- `scripts/55_evaluate_open_set_holdout.py` removes selected identities from
  the enrollment gallery and evaluates unknown-fish rejection, false-accept
  rate, and known-ID accuracy under an open-set holdout protocol.
- `scripts/56_build_vmf_identity_model.py` builds a probabilistic vMF identity
  model with per-fish mean directions and concentration on the feature sphere.
- `scripts/57_evaluate_vmf_open_set_holdout.py` evaluates the vMF identity
  posterior under the same open-set holdout protocol.
- `scripts/58_export_canonical_dataset.py` exports an anatomy-canonicalized
  dataset using length and body-width keypoints.
- `scripts/59_evaluate_canonicalization_open_set.py` compares raw and
  canonicalized identity inputs with prototype and vMF open-set heads.
- `src/fish_industrial/canonicalization.py` provides the affine head-tail and
  body-width normalization used for the canonical identity-input experiment.
- `scripts/64_build_anatomical_identity_field.py` builds per-fish canonical
  body-surface texture fields from reference crops.
- `scripts/65_evaluate_identity_field_open_set.py` evaluates those anatomical
  texture identity fields under the same open-set holdout protocol.
- `src/fish_industrial/texture_identity_field.py` implements the
  `A_i(u,v)` identity-field representation, field scoring, and decision export.
- `scripts/66_retire_identity_from_gallery.py` creates an active-only gallery
  after one or more identities leave the monitored cohort.
- `scripts/67_evaluate_open_cohort_events.py` evaluates the complete event
  semantics for active known fish, new unenrolled fish, and retired fish that
  must be routed to review rather than accepted as active IDs.
- `scripts/68_evaluate_conformal_open_cohort_events.py` calibrates conformal
  prediction sets from active known identities and evaluates safe vs unsafe
  actions across active, new, and retired open-cohort events.
- `scripts/75_evaluate_open_set_risk_calibration.py` reports calibration and
  rejection-risk metrics required for open-cohort identity maintenance:
  active identity ECE/Brier, knownness Brier, unknown AUROC, FPR@95TPR,
  average conformal set size, and review rate.
- `scripts/74_evaluate_online_bayesian_identity_filter.py` implements the
  sequential `p(z_t | o_t, H_{t-1})` layer: active fish are maintained as
  online-updated identity states, while new or retired fish are routed to
  review/enrollment instead of being forced into a fixed class.
- `src/fish_industrial/nonparametric_identity.py` and
  `scripts/80_evaluate_nonparametric_open_cohort.py` implement an explicit
  non-exhaustive identity posterior with a Dirichlet-process-style `NEW` state.
  The report gives alpha sensitivity, safe-action rate, unsafe auto-acceptance,
  new-fish detection, and retired-ID safe routing.
- `scripts/76_evaluate_longitudinal_growth_adaptation.py` simulates gradual
  morphometric growth and visual-score drift, then compares static identity
  states with online-updated identity states while requiring posterior and
  visual-margin agreement before automatic acceptance.
- `scripts/77_init_open_cohort_study_template.py` creates the stricter
  real-data template needed for open-cohort and longitudinal claims: capture
  sessions, cohort events, protocol targets, videos, and identity annotations.
- `scripts/78_validate_open_cohort_study.py` validates whether a real dataset
  has enough identities, sessions, cameras, tracklets, new/retired events,
  morphometrics, and temporal span for open-cohort, longitudinal, or
  strong-paper claims.
- `scripts/79_plan_open_cohort_collection.py` plans the real prospective
  collection before field work starts. It writes `capture_schedule.csv`,
  `cohort_event_plan.csv`, `annotation_workload.csv`,
  `protocol_split_plan.json`, and `open_cohort_collection_plan.md`.
- `scripts/81_import_coco_to_open_cohort.py` converts existing
  RTMDet/MMDetection COCO-style instance annotations into the stricter
  open-cohort schema, including bbox-derived geometry proxies, optional
  reference crops, session metadata, cohort-event metadata, raw COCO polygon
  segmentation, mask-derived geometry/keypoint proxies, and explicit pseudo-ID
  warnings when no true individual-ID pattern is supplied.
- `scripts/82_discover_measurement_assets.py` scans archived measurement
  projects for COCO candidates, segmentation/mask datasets, videos, weights, and
  fish-related configs, then writes import reports and candidate commands for
  `81_import_coco_to_open_cohort.py`.
- `scripts/83_validate_mask_geometry_import.py` validates imported COCO polygon
  masks after conversion, reporting mask-geometry coverage, length/width
  keypoint coverage, geometry sources, and whether the imported labels are
  pseudo/category IDs rather than true biological individual IDs.
- `scripts/69_evaluate_video_identity_maintenance.py` converts crop/frame-level
  identity decisions into video-level maintenance metrics: IDF1, identity
  switches per hour, per-day continuity, tracklet majority accuracy, and review
  burden, plus new identity discovery purity/recall when an event protocol is
  supplied.
- `scripts/60_build_active_sampling_plan.py` turns pairwise ambiguity into a
  targeted re-imaging, reference-crop, and manual-confirmation plan.
- `scripts/73_evaluate_active_sampling_closed_loop.py` tests that plan in a
  controlled re-imaging simulation by adding extra reference crops for the
  selected target identities and comparing against a same-budget non-target
  control gallery.
- `src/fish_industrial/active_sampling.py` combines visual prototype
  similarity, morphometric overlap, top-k ambiguity, tracklet ambiguity, and
  data coverage into pair-level active-sensing priorities.
- `scripts/61_evaluate_encoder_open_set.py` benchmarks replaceable identity
  encoders under the same raw/canonical open-set holdout protocol.
- `scripts/62_check_dinov2_encoder.py` checks optional DINOv2 support, PyTorch
  Hub cache state, sample feature extraction, and an optional DINOv2 open-set
  benchmark without adding DINOv2 to the default smoke test.
- `scripts/63_train_fish_ssl_encoder.py` trains a lightweight
  masked-reconstruction fish-domain encoder on raw or anatomy-canonicalized fish
  crops, providing an executable hook for future MAE/DINO-style fish-video
  self-supervised pretraining.
- `src/fish_industrial/feature_encoders.py` provides local HSV, fish
  color-texture, optional DINOv2, and optional fish-domain SSL feature
  extractors.
- `src/fish_industrial/encoder_benchmark.py` builds encoder-specific identity
  prototypes and reports known-ID accuracy, unknown recall, false-accept rate,
  operational accuracy, and score separation.
- `scripts/run_open_cohort_lifecycle_demo.ps1` runs the full open-cohort
  lifecycle demo in one command.
- `scripts/72_generate_research_evidence_matrix.py` generates a
  claim-to-experiment matrix for the upgraded open-cohort identity-maintenance
  narrative.
- `scripts/85_generate_manuscript_claim_gate.py` converts evidence into
  allowed, conditional, and forbidden manuscript wording, blocking real farm,
  real longitudinal, cross-tank, cross-farm, or biological-ID claims until the
  corresponding data gates pass.
- `docs/OPEN_COHORT_GOAL_AUDIT.md` maps the open-cohort research target to the
  implemented scripts, evidence files, verification commands, and remaining
  real-data boundaries.
- `scripts/run_continual_update.ps1` connects `continual_jobs/` to gallery
  rebuilding and optional deep-training-plan generation.

## Acceptance Check

Run:

```powershell
python scripts\check_project_readiness.py
```

The open-cohort engineering loop is ready when the report includes:

```text
standalone_engineering_flow: true
open_cohort_lifecycle_ready: true
closed_loop_pass: true
after_continual_unknown_observations: 0
identity_memory_identities: 4
identity_dashboard_present: true
open_set_unknown_recall: 1.0
vmf_open_set_unknown_recall: 1.0
canonicalization_eval_present: true
identity_field_eval_present: true
active_sampling_plan_present: true
active_sampling_closed_loop_present: true
active_sampling_closed_loop_active_delta_mean_margin: <reported>
active_sampling_closed_loop_active_delta_target_mean_margin: <reported>
active_sampling_closed_loop_control_delta_mean_margin: <reported>
encoder_benchmark_present: true
open_cohort_event_eval_present: true
open_cohort_event_retired_recall: 1.0
conformal_open_cohort_eval_present: true
conformal_open_cohort_unsafe_auto_accept_rate: 0.0
open_set_risk_calibration_present: true
open_set_risk_calibration_unknown_auroc: <reported>
open_set_risk_calibration_fpr_at_95_tpr: <reported>
open_set_risk_calibration_active_identity_ece: <reported>
open_set_risk_calibration_mean_conformal_set_size: <reported>
online_bayesian_filter_present: true
online_bayesian_filter_active_auto_accept_accuracy: 1.0
online_bayesian_filter_non_active_safe_routing_rate: 1.0
online_bayesian_filter_unsafe_auto_accept_rate: 0.0
online_bayesian_filter_state_updates: <reported>
morphometric_fusion_effect_present: true
morphometric_fusion_margin_gain_mean: <reported>
morphometric_fusion_entropy_reduction_mean: <reported>
morphometric_ambiguity_challenge_present: true
morphometric_ambiguity_full_accuracy: <reported>
morphometric_ambiguity_recovered_rate: <reported>
morphometric_ambiguity_harmed_rate: <reported>
video_identity_eval_present: true
video_identity_idf1: 1.0
video_identity_switches_per_hour: 0.0
video_identity_tracklet_majority_accuracy: 1.0
video_identity_event_eval_present: true
video_identity_event_new_discovery_purity: 0.2
video_identity_event_new_discovery_recall: 1.0
research_evidence_matrix_present: true
research_evidence_claims: 14
research_evidence_verified_claims: <reported>
research_evidence_missing_claims: []
manuscript_claim_gate_present: true
manuscript_claim_gate_ready: true
manuscript_claim_gate_blocked_claims: <reported>
manuscript_claim_gate_real_open_cohort_ready: false
manuscript_claim_gate_real_longitudinal_ready: false
mask_geometry_validation_present: true
mask_geometry_ready: true
mask_geometry_pseudo_id_warning: <reported>
```

`dinov2_check_present` is optional. It becomes true after running
`python scripts\62_check_dinov2_encoder.py`; DINOv2 model loading is not required
for the default acceptance gate because it may need a large PyTorch Hub download.
If `--run-benchmark` is used, the readiness report also lists DINOv2 raw vs
anatomy-canonicalized open-set metrics. Those metrics are optional research
evidence for replacing CLIP-style encoders with self-supervised visual features.
`fish_ssl_training_present` and `fish_ssl_eval_present` are also optional. They
confirm that the local masked-reconstruction fish encoder has been trained and
evaluated under the same open-set protocol.

The three reported Windows font paths are fallback font locations used by the
demo renderer and are not dataset or model dependencies.

## Portable Release Check

Build a clean transferable package:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_portable_release.ps1
```

Then run the package-level smoke test:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\smoke_test_portable_release.ps1 -PackagePath dist\industrial_fish_measurement_reid_portable
```

A passing smoke test means the clean copy can execute the complete open-cohort
engineering loop without relying on the original working folder.

## Still Needed for the Final Production Model

The folder does not yet include your final trained CADL/CLIP-ReID checkpoint.
Add it when available:

1. `models/cadl_clipreid/`: CADL/CLIP-ReID checkpoint, config, label map, and
   runtime feature extractor module.
2. `models/fish_measurement/`: detector/pose/measurement checkpoint, config,
   calibration files, and runtime measurement module.
3. Real training recipes behind the generated command manifests if you want
   `-Run` to start full GPU training directly.
4. A production front-end service if the static HTML dashboard is not enough.

## Bottom Line

This folder is now a runnable engineering package with production extension
points. It can validate data format, inference flow, open-set enrollment,
continual-data management, video/stereo input preparation, result storage, and
dashboard display. After the real CADL/CLIP-ReID and measurement-model weights
are copied in, the same interfaces can be used for the final deployment flow.

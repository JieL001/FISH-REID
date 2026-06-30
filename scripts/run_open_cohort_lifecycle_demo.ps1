$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Dataset = "data\demo_dataset"
$ModelDir = "models"
$Bundle = "deploy_bundle"
$InitialRun = "outputs\deploy_inference"
$InitialObservations = "outputs\identity_observations"
$InitialProfiles = "outputs\identity_profiles"
$ReviewDecisions = "outputs\identity_profiles\review_decisions_demo.csv"
$AfterRun = "outputs\deploy_inference_after_continual"
$AfterObservations = "outputs\identity_observations_after_continual"
$AfterProfiles = "outputs\identity_profiles_after_continual"
$Validation = "outputs\closed_loop_validation"
$IdentityMemory = "outputs\identity_memory"
$IdentityMemoryDashboard = "outputs\identity_memory_dashboard"
$MorphometricPriors = "outputs\morphometric_identity_priors"
$BayesianIdentity = "outputs\bayesian_identity_decisions"
$MorphometricFusionEffect = "outputs\morphometric_fusion_effect_eval"
$MorphometricAmbiguityChallenge = "outputs\morphometric_ambiguity_challenge_eval"
$TrackletIdentity = "outputs\tracklet_identity_posteriors"
$OpenSetHoldout = "outputs\open_set_holdout_eval"
$VMFOpenSetHoldout = "outputs\vmf_open_set_holdout_eval"
$CanonicalizationOpenSet = "outputs\canonicalization_open_set_eval"
$IdentityFieldOpenSet = "outputs\identity_field_open_set_eval"
$ActiveSampling = "outputs\active_sampling_plan"
$ActiveSamplingClosedLoop = "outputs\active_sampling_closed_loop_eval"
$EncoderOpenSet = "outputs\encoder_open_set_eval"
$OpenCohortEvents = "outputs\open_cohort_event_eval"
$ConformalOpenCohortEvents = "outputs\conformal_open_cohort_event_eval"
$OpenSetRiskCalibration = "outputs\open_set_risk_calibration_eval"
$OnlineBayesianFilter = "outputs\online_bayesian_filter_eval"
$NonparametricOpenCohort = "outputs\nonparametric_open_cohort_eval"
$LongitudinalGrowthAdaptation = "outputs\longitudinal_growth_adaptation_eval"
$VideoIdentityMaintenance = "outputs\video_identity_maintenance_eval"
$VideoIdentityEventMaintenance = "outputs\video_identity_maintenance_event_eval"
$OpenCohortStudyValidation = "outputs\open_cohort_study_validation"
$OpenCohortCollectionPlan = "outputs\open_cohort_collection_plan"
$MaskFixtureSource = "data\mask_geometry_fixture_source"
$MaskFixtureImported = "data\mask_geometry_fixture_imported"
$MaskGeometryValidation = "outputs\mask_geometry_validation"
$ResearchEvidenceMatrix = "outputs\research_evidence_matrix"
$ManuscriptClaimGate = "outputs\manuscript_claim_gate"

Write-Host "Step 1/34: create demo dataset and initial models"
powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1 -Dataset $Dataset -ModelDir $ModelDir -MakeDemo

Write-Host "Step 2/34: export initial deployment bundle"
powershell -ExecutionPolicy Bypass -File scripts\export_deploy.ps1 -ModelDir $ModelDir -Bundle $Bundle

Write-Host "Step 3/34: run initial deployment inference"
powershell -ExecutionPolicy Bypass -File scripts\infer_deploy.ps1 -Dataset $Dataset -Bundle $Bundle -Output $InitialRun

Write-Host "Step 4/34: export initial identity observations and profiles"
python scripts\35_export_identity_observations.py --results "$InitialRun\results" --output $InitialObservations
python scripts\36_build_identity_profiles.py --observations "$InitialObservations\identity_measurement_observations.csv" --output $InitialProfiles

Write-Host "Step 5/34: create review decisions and stage reviewed samples"
python scripts\39_create_review_decisions_template.py --unknown-queue "$InitialProfiles\unknown_enrollment_queue.csv" --output $ReviewDecisions --demo-autofill-source-id
python scripts\37_stage_profile_continual_update.py --profiles-dir $InitialProfiles --dataset $Dataset --run-dir $InitialRun --review-decisions $ReviewDecisions

Write-Host "Step 6/34: apply continual update and refresh deployment bundle"
powershell -ExecutionPolicy Bypass -File scripts\run_continual_update.ps1 -RunDir $InitialRun -Dataset $Dataset -ModelDir $ModelDir -Bundle $Bundle

Write-Host "Step 7/34: infer again after continual update"
powershell -ExecutionPolicy Bypass -File scripts\infer_deploy.ps1 -Dataset $Dataset -Bundle $Bundle -Output $AfterRun
python scripts\35_export_identity_observations.py --results "$AfterRun\results" --output $AfterObservations
python scripts\36_build_identity_profiles.py --observations "$AfterObservations\identity_measurement_observations.csv" --output $AfterProfiles

Write-Host "Step 8/34: validate before/after closed loop"
python scripts\38_validate_continual_closed_loop.py `
  --before-summary "$InitialObservations\identity_measurement_observations_summary.json" `
  --after-summary "$AfterObservations\identity_measurement_observations_summary.json" `
  --update-report "$ModelDir\continual_update_report.json" `
  --output $Validation

Write-Host "Step 9/34: build lifelong identity memory"
python scripts\43_build_identity_memory.py `
  --observations "$AfterObservations\identity_measurement_observations.csv" `
  --profiles "$AfterProfiles\identity_profiles.json" `
  --review-decisions $ReviewDecisions `
  --update-report "$ModelDir\continual_update_report.json" `
  --output $IdentityMemory
python scripts\44_export_identity_memory_dashboard.py --memory "$IdentityMemory\identity_memory.json" --output $IdentityMemoryDashboard

Write-Host "Step 10/34: build morphometric identity priors"
python scripts\52_build_morphometric_identity_priors.py --profiles "$AfterProfiles\identity_profiles.json" --output $MorphometricPriors

Write-Host "Step 11/34: fuse visual ReID with morphometric priors"
python scripts\53_apply_bayesian_identity_fusion.py `
  --results "$AfterRun\results" `
  --priors "$MorphometricPriors\morphometric_identity_priors.json" `
  --bundle $Bundle `
  --output $BayesianIdentity

Write-Host "Step 12/34: evaluate morphometric contribution to identity posterior"
python scripts\70_evaluate_morphometric_fusion_effect.py `
  --results "$BayesianIdentity\results" `
  --priors "$MorphometricPriors\morphometric_identity_priors.json" `
  --output $MorphometricFusionEffect

Write-Host "Step 13/34: run controlled morphometric ambiguity challenge"
python scripts\71_evaluate_morphometric_ambiguity_challenge.py `
  --results "$BayesianIdentity\results" `
  --priors "$MorphometricPriors\morphometric_identity_priors.json" `
  --output $MorphometricAmbiguityChallenge

Write-Host "Step 14/34: aggregate frame decisions into tracklet identity posteriors"
python scripts\54_build_tracklet_identity_posterior.py `
  --results "$BayesianIdentity\results" `
  --output $TrackletIdentity

Write-Host "Step 15/34: evaluate open-set holdout rejection"
python scripts\55_evaluate_open_set_holdout.py `
  --dataset $Dataset `
  --output $OpenSetHoldout

Write-Host "Step 16/34: evaluate vMF probabilistic identity holdout"
python scripts\57_evaluate_vmf_open_set_holdout.py `
  --dataset $Dataset `
  --output $VMFOpenSetHoldout

Write-Host "Step 17/34: evaluate anatomy-canonicalized open-set inputs"
python scripts\59_evaluate_canonicalization_open_set.py `
  --dataset $Dataset `
  --output $CanonicalizationOpenSet

Write-Host "Step 18/34: evaluate anatomy-canonicalized texture identity fields"
python scripts\65_evaluate_identity_field_open_set.py `
  --dataset $Dataset `
  --output $IdentityFieldOpenSet `
  --threshold 0.50

Write-Host "Step 19/34: build confusion-driven active sampling plan"
python scripts\60_build_active_sampling_plan.py `
  --gallery "$Bundle\reid_gallery.json" `
  --profiles "$AfterProfiles\identity_profiles.json" `
  --results-dir "$BayesianIdentity\results" `
  --tracklet-csv "$TrackletIdentity\tracklet_identity_posteriors.csv" `
  --output $ActiveSampling

Write-Host "Step 20/34: evaluate active-sampling closed-loop re-imaging simulation"
python scripts\73_evaluate_active_sampling_closed_loop.py `
  --dataset $Dataset `
  --active-plan "$ActiveSampling\active_sampling_plan.json" `
  --output $ActiveSamplingClosedLoop

Write-Host "Step 21/34: benchmark replaceable identity encoders"
python scripts\61_evaluate_encoder_open_set.py `
  --dataset $Dataset `
  --output $EncoderOpenSet `
  --encoder hsv `
  --encoder color_texture

Write-Host "Step 22/34: evaluate open-cohort events with new and retired identities"
python scripts\67_evaluate_open_cohort_events.py `
  --dataset $Dataset `
  --output $OpenCohortEvents

Write-Host "Step 23/34: evaluate conformal risk control on open-cohort events"
python scripts\68_evaluate_conformal_open_cohort_events.py `
  --event-output $OpenCohortEvents `
  --output $ConformalOpenCohortEvents `
  --alpha 0.05

Write-Host "Step 24/34: evaluate open-set risk calibration metrics"
python scripts\75_evaluate_open_set_risk_calibration.py `
  --event-output $OpenCohortEvents `
  --conformal-output $ConformalOpenCohortEvents `
  --output $OpenSetRiskCalibration `
  --bins 10

Write-Host "Step 25/34: evaluate online Bayesian identity-state filter"
python scripts\74_evaluate_online_bayesian_identity_filter.py `
  --results "$OpenCohortEvents\inference\results" `
  --event-protocol "$OpenCohortEvents\open_cohort_event_protocol.json" `
  --priors "$MorphometricPriors\morphometric_identity_priors.json" `
  --output $OnlineBayesianFilter

Write-Host "Step 26/34: evaluate nonparametric new-identity posterior"
python scripts\80_evaluate_nonparametric_open_cohort.py `
  --results "$OpenCohortEvents\inference\results" `
  --event-protocol "$OpenCohortEvents\open_cohort_event_protocol.json" `
  --priors "$MorphometricPriors\morphometric_identity_priors.json" `
  --output $NonparametricOpenCohort

Write-Host "Step 27/34: evaluate longitudinal growth-drift identity adaptation"
python scripts\76_evaluate_longitudinal_growth_adaptation.py `
  --results "$OpenCohortEvents\inference\results" `
  --event-protocol "$OpenCohortEvents\open_cohort_event_protocol.json" `
  --priors "$MorphometricPriors\morphometric_identity_priors.json" `
  --output $LongitudinalGrowthAdaptation

Write-Host "Step 28/34: evaluate video-level identity maintenance and discovery purity"
python scripts\69_evaluate_video_identity_maintenance.py `
  --results "$TrackletIdentity\results" `
  --output $VideoIdentityMaintenance `
  --prediction-mode tracklet `
  --fps 12
python scripts\69_evaluate_video_identity_maintenance.py `
  --results "$OpenCohortEvents\inference\results" `
  --output $VideoIdentityEventMaintenance `
  --prediction-mode raw `
  --fps 12 `
  --event-protocol "$OpenCohortEvents\open_cohort_event_protocol.json"

Write-Host "Step 29/34: validate real open-cohort study readiness gates"
python scripts\78_validate_open_cohort_study.py `
  --dataset $Dataset `
  --output "$OpenCohortStudyValidation\open_cohort_study_report.json"

Write-Host "Step 30/34: plan prospective real open-cohort data collection"
python scripts\79_plan_open_cohort_collection.py --output $OpenCohortCollectionPlan

Write-Host "Step 31/34: create portable COCO polygon fixture"
python scripts\84_make_mask_geometry_fixture.py --output $MaskFixtureSource --overwrite

Write-Host "Step 32/34: import and validate mask-derived measurement geometry"
python scripts\81_import_coco_to_open_cohort.py `
  --coco-json "$MaskFixtureSource\annotations\instances_fixture.json" `
  --image-root "$MaskFixtureSource\images" `
  --output $MaskFixtureImported `
  --id-mode category `
  --session-id MASK_FIXTURE `
  --date 2026-01-01 `
  --tank-id mask_fixture `
  --camera-id c1 `
  --no-copy-images `
  --no-crop-reference
python scripts\83_validate_mask_geometry_import.py `
  --dataset $MaskFixtureImported `
  --output-dir $MaskGeometryValidation

Write-Host "Step 33/34: generate research evidence matrix"
python scripts\72_generate_research_evidence_matrix.py --output $ResearchEvidenceMatrix

Write-Host "Step 34/34: generate manuscript claim gate"
python scripts\85_generate_manuscript_claim_gate.py --output $ManuscriptClaimGate

Write-Host "Open-cohort lifecycle demo completed."
Write-Host "Validation report: $Validation\continual_closed_loop_report.md"
Write-Host "Identity memory: $IdentityMemory\identity_memory_summary.md"
Write-Host "Identity dashboard: $IdentityMemoryDashboard\index.html"
Write-Host "Morphometric fusion effect report: $MorphometricFusionEffect\morphometric_fusion_report.md"
Write-Host "Morphometric ambiguity challenge report: $MorphometricAmbiguityChallenge\morphometric_ambiguity_challenge_report.md"
Write-Host "Tracklet identity report: $TrackletIdentity\tracklet_identity_report.md"
Write-Host "Open-set holdout report: $OpenSetHoldout\open_set_holdout_report.md"
Write-Host "vMF open-set holdout report: $VMFOpenSetHoldout\vmf_open_set_holdout_report.md"
Write-Host "Canonicalization open-set report: $CanonicalizationOpenSet\canonicalization_open_set_report.md"
Write-Host "Identity-field open-set report: $IdentityFieldOpenSet\identity_field_open_set_report.md"
Write-Host "Active sampling report: $ActiveSampling\active_sampling_report.md"
Write-Host "Active sampling closed-loop report: $ActiveSamplingClosedLoop\active_sampling_closed_loop_report.md"
Write-Host "Encoder benchmark report: $EncoderOpenSet\encoder_open_set_report.md"
Write-Host "Open-cohort event report: $OpenCohortEvents\open_cohort_event_report.md"
Write-Host "Conformal open-cohort report: $ConformalOpenCohortEvents\conformal_open_cohort_event_report.md"
Write-Host "Open-set risk calibration report: $OpenSetRiskCalibration\open_set_risk_calibration_report.md"
Write-Host "Online Bayesian filter report: $OnlineBayesianFilter\online_bayesian_filter_report.md"
Write-Host "Nonparametric open-cohort report: $NonparametricOpenCohort\nonparametric_open_cohort_report.md"
Write-Host "Longitudinal growth adaptation report: $LongitudinalGrowthAdaptation\longitudinal_growth_adaptation_report.md"
Write-Host "Video identity maintenance report: $VideoIdentityMaintenance\video_identity_maintenance_report.md"
Write-Host "Video identity event report: $VideoIdentityEventMaintenance\video_identity_maintenance_report.md"
Write-Host "Open-cohort study readiness report: $OpenCohortStudyValidation\open_cohort_study_report.md"
Write-Host "Open-cohort collection plan: $OpenCohortCollectionPlan\open_cohort_collection_plan.md"
Write-Host "Mask geometry validation: $MaskGeometryValidation\mask_geometry_validation.md"
Write-Host "Research evidence matrix: $ResearchEvidenceMatrix\research_evidence_matrix.md"
Write-Host "Manuscript claim gate: $ManuscriptClaimGate\manuscript_claim_gate.md"



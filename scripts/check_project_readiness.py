from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


REQUIRED_FILES = [
    "START_HERE.md",
    "README.md",
    "CAPABILITY_STATUS.md",
    "requirements.txt",
    "scripts/00_init_dataset_template.py",
    "scripts/run_full_project.ps1",
    "scripts/setup_cuda_env.ps1",
    "scripts/check_cuda_env.ps1",
    "scripts/train_all.ps1",
    "scripts/export_deploy.ps1",
    "scripts/infer_deploy.ps1",
    "scripts/10_train_reid_model.py",
    "scripts/11_train_measurement_calibration.py",
    "scripts/12_export_deployment_bundle.py",
    "scripts/13_infer_deployment.py",
    "scripts/14_apply_continual_job.py",
    "scripts/15_build_cadl_gallery.py",
    "scripts/16_prepare_cadl_runtime_bundle.ps1",
    "scripts/20_validate_dataset.py",
    "scripts/30_prepare_video_dataset.py",
    "scripts/31_sync_stereo_pairs.py",
    "scripts/32_results_to_sqlite.py",
    "scripts/33_export_static_dashboard.py",
    "scripts/34_render_result_video.py",
    "scripts/35_export_identity_observations.py",
    "scripts/36_build_identity_profiles.py",
    "scripts/37_stage_profile_continual_update.py",
    "scripts/38_validate_continual_closed_loop.py",
    "scripts/39_create_review_decisions_template.py",
    "scripts/43_build_identity_memory.py",
    "scripts/44_export_identity_memory_dashboard.py",
    "scripts/45_prepare_inference_inputs.py",
    "scripts/46_prepare_external_measurement_json.py",
    "scripts/47_audit_production_inference.py",
    "scripts/48_preflight_deployment.py",
    "scripts/49_calibrate_reid_threshold.py",
    "scripts/50_calibrate_conformal_identity.py",
    "scripts/51_apply_conformal_identity.py",
    "scripts/52_build_morphometric_identity_priors.py",
    "scripts/53_apply_bayesian_identity_fusion.py",
    "scripts/54_build_tracklet_identity_posterior.py",
    "scripts/55_evaluate_open_set_holdout.py",
    "scripts/56_build_vmf_identity_model.py",
    "scripts/57_evaluate_vmf_open_set_holdout.py",
    "scripts/58_export_canonical_dataset.py",
    "scripts/59_evaluate_canonicalization_open_set.py",
    "scripts/60_build_active_sampling_plan.py",
    "scripts/61_evaluate_encoder_open_set.py",
    "scripts/62_check_dinov2_encoder.py",
    "scripts/63_train_fish_ssl_encoder.py",
    "scripts/64_build_anatomical_identity_field.py",
    "scripts/65_evaluate_identity_field_open_set.py",
    "scripts/66_retire_identity_from_gallery.py",
    "scripts/67_evaluate_open_cohort_events.py",
    "scripts/68_evaluate_conformal_open_cohort_events.py",
    "scripts/69_evaluate_video_identity_maintenance.py",
    "scripts/70_evaluate_morphometric_fusion_effect.py",
    "scripts/71_evaluate_morphometric_ambiguity_challenge.py",
    "scripts/72_generate_research_evidence_matrix.py",
    "scripts/73_evaluate_active_sampling_closed_loop.py",
    "scripts/74_evaluate_online_bayesian_identity_filter.py",
    "scripts/75_evaluate_open_set_risk_calibration.py",
    "scripts/76_evaluate_longitudinal_growth_adaptation.py",
    "scripts/77_init_open_cohort_study_template.py",
    "scripts/78_validate_open_cohort_study.py",
    "scripts/79_plan_open_cohort_collection.py",
    "scripts/80_evaluate_nonparametric_open_cohort.py",
    "scripts/81_import_coco_to_open_cohort.py",
    "scripts/82_discover_measurement_assets.py",
    "scripts/83_validate_mask_geometry_import.py",
    "scripts/84_make_mask_geometry_fixture.py",
    "scripts/85_generate_manuscript_claim_gate.py",
    "src/fish_industrial/risk_control.py",
    "src/fish_industrial/bayesian_identity.py",
    "src/fish_industrial/nonparametric_identity.py",
    "src/fish_industrial/tracklet_identity.py",
    "src/fish_industrial/vmf_identity.py",
    "src/fish_industrial/canonicalization.py",
    "src/fish_industrial/active_sampling.py",
    "src/fish_industrial/feature_encoders.py",
    "src/fish_industrial/encoder_benchmark.py",
    "src/fish_industrial/texture_identity_field.py",
    "scripts/train_cadl_clipreid.ps1",
    "scripts/train_measurement_model.ps1",
    "scripts/run_continual_update.ps1",
    "scripts/run_open_cohort_lifecycle_demo.ps1",
    "scripts/build_portable_release.ps1",
    "scripts/smoke_test_portable_release.ps1",
    "src/fish_industrial/pipeline.py",
    "src/fish_industrial/gallery.py",
    "src/fish_industrial/measurement.py",
    "src/fish_industrial/database.py",
    "src/fish_industrial/identity_memory.py",
    "src/fish_industrial/backends/reid_backend.py",
    "src/fish_industrial/backends/measurement_backend.py",
    "configs/cadl_clipreid/cadl_clipreid_market.yml",
    "configs/measurement_backend.external_json.template.json",
    "envs/cadl_cuda121.yml",
    "runtime/cadl_clipreid_runtime.py",
    "docs/MEASUREMENT_IDENTITY_OBSERVATION_SCHEMA.md",
]


def scan_external_paths() -> list[dict]:
    pattern = re.compile(r"([A-Za-z]:\\|\\.\\.\\|\\.\\./|/home/|/mnt/)")
    hits = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.name == "check_project_readiness.py":
            continue
        if any(part in {"outputs", "data", "models", "deploy_bundle", "__pycache__"} for part in path.parts):
            continue
        if path.suffix.lower() not in {".py", ".ps1", ".md", ".json", ".txt"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "C:\\Windows\\Fonts\\" in line:
                continue
            if pattern.search(line):
                hits.append({"file": str(path.relative_to(ROOT)), "line": lineno, "text": line.strip()})
    return hits


def read_json_optional(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return {"_error": "json_decode_failed"}


def check_lifecycle_outputs() -> dict[str, Any]:
    validation = read_json_optional(ROOT / "outputs/closed_loop_validation/continual_closed_loop_report.json")
    memory = read_json_optional(ROOT / "outputs/identity_memory/identity_memory.json")
    deploy_gallery = read_json_optional(ROOT / "deploy_bundle/reid_gallery.json")
    observations = read_json_optional(ROOT / "outputs/identity_observations_after_continual/identity_measurement_observations_summary.json")
    open_set = read_json_optional(ROOT / "outputs/open_set_holdout_eval/open_set_holdout_metrics.json")
    vmf_open_set = read_json_optional(ROOT / "outputs/vmf_open_set_holdout_eval/vmf_open_set_holdout_metrics.json")
    canonicalization = read_json_optional(
        ROOT / "outputs/canonicalization_open_set_eval/canonicalization_open_set_summary.json"
    )
    identity_field = read_json_optional(ROOT / "outputs/identity_field_open_set_eval/identity_field_open_set_summary.json")
    active_sampling = read_json_optional(ROOT / "outputs/active_sampling_plan/active_sampling_plan.json")
    active_sampling_closed_loop = read_json_optional(
        ROOT / "outputs/active_sampling_closed_loop_eval/active_sampling_closed_loop_summary.json"
    )
    encoder_benchmark = read_json_optional(ROOT / "outputs/encoder_open_set_eval/encoder_open_set_summary.json")
    dinov2_check = read_json_optional(ROOT / "outputs/dinov2_encoder_check/dinov2_encoder_check.json")
    fish_ssl_report = read_json_optional(ROOT / "models/fish_ssl_encoder/fish_ssl_training_report.json")
    fish_ssl_eval = read_json_optional(ROOT / "outputs/fish_ssl_encoder_eval/encoder_open_set_summary.json")
    open_cohort_events = read_json_optional(ROOT / "outputs/open_cohort_event_eval/open_cohort_event_metrics.json")
    conformal_open_cohort_events = read_json_optional(
        ROOT / "outputs/conformal_open_cohort_event_eval/conformal_open_cohort_event_metrics.json"
    )
    open_set_risk_calibration = read_json_optional(
        ROOT / "outputs/open_set_risk_calibration_eval/open_set_risk_calibration_summary.json"
    )
    online_bayesian_filter = read_json_optional(
        ROOT / "outputs/online_bayesian_filter_eval/online_bayesian_filter_summary.json"
    )
    nonparametric_open_cohort = read_json_optional(
        ROOT / "outputs/nonparametric_open_cohort_eval/nonparametric_open_cohort_summary.json"
    )
    longitudinal_growth = read_json_optional(
        ROOT / "outputs/longitudinal_growth_adaptation_eval/longitudinal_growth_adaptation_summary.json"
    )
    morphometric_fusion = read_json_optional(
        ROOT / "outputs/morphometric_fusion_effect_eval/morphometric_fusion_summary.json"
    )
    morphometric_ambiguity = read_json_optional(
        ROOT / "outputs/morphometric_ambiguity_challenge_eval/morphometric_ambiguity_challenge_summary.json"
    )
    video_identity = read_json_optional(
        ROOT / "outputs/video_identity_maintenance_eval/video_identity_maintenance_summary.json"
    )
    video_identity_event = read_json_optional(
        ROOT / "outputs/video_identity_maintenance_event_eval/video_identity_maintenance_summary.json"
    )
    research_evidence = read_json_optional(ROOT / "outputs/research_evidence_matrix/research_evidence_matrix.json")
    open_cohort_study = read_json_optional(
        ROOT / "outputs/open_cohort_study_validation/open_cohort_study_report.json"
    )
    collection_plan = read_json_optional(
        ROOT / "outputs/open_cohort_collection_plan/open_cohort_collection_plan.json"
    )
    mask_geometry_validation = read_json_optional(
        ROOT / "outputs/mask_geometry_validation/mask_geometry_validation.json"
    )
    manuscript_claim_gate = read_json_optional(
        ROOT / "outputs/manuscript_claim_gate/manuscript_claim_gate.json"
    )
    dashboard = ROOT / "outputs/identity_memory_dashboard/index.html"
    dashboard_assets = ROOT / "outputs/identity_memory_dashboard/assets"
    canonical_rows = canonicalization.get("comparisons", []) if canonicalization else []
    active_top_pairs = active_sampling.get("top_pairs", []) if active_sampling else []
    encoder_rows = encoder_benchmark.get("comparisons", []) if encoder_benchmark else []
    identity_field_metrics = identity_field.get("evaluation", {}).get("metrics", {}) if identity_field else {}
    return {
        "closed_loop_report_present": bool(validation),
        "closed_loop_pass": validation.get("closed_loop_pass") if validation else None,
        "identity_memory_present": bool(memory),
        "identity_memory_identities": memory.get("summary", {}).get("identities") if memory else None,
        "identity_memory_observations": memory.get("summary", {}).get("observations") if memory else None,
        "after_continual_unknown_observations": observations.get("unknown_observations") if observations else None,
        "deploy_bundle_gallery_ids": deploy_gallery.get("fish_ids", []) if deploy_gallery else [],
        "identity_dashboard_present": dashboard.exists(),
        "identity_dashboard_assets": len(list(dashboard_assets.glob("*"))) if dashboard_assets.exists() else 0,
        "open_set_holdout_present": bool(open_set),
        "open_set_unknown_recall": open_set.get("unknown_recall") if open_set else None,
        "open_set_false_accept_rate": open_set.get("unknown_false_accept_rate") if open_set else None,
        "vmf_open_set_holdout_present": bool(vmf_open_set),
        "vmf_open_set_unknown_recall": vmf_open_set.get("unknown_recall") if vmf_open_set else None,
        "vmf_open_set_false_accept_rate": vmf_open_set.get("unknown_false_accept_rate") if vmf_open_set else None,
        "canonicalization_eval_present": bool(canonicalization),
        "canonicalization_exported_images": canonicalization.get("canonical_manifest", {}).get("images")
        if canonicalization
        else None,
        "canonicalization_comparisons": [
            {
                "input": row.get("input"),
                "head": row.get("head"),
                "known_rank1_accuracy": row.get("known_rank1_accuracy"),
                "unknown_recall": row.get("unknown_recall"),
                "unknown_false_accept_rate": row.get("unknown_false_accept_rate"),
                "operational_accuracy": row.get("operational_accuracy"),
            }
            for row in canonical_rows
        ],
        "identity_field_eval_present": bool(identity_field),
        "identity_field_known_rank1_accuracy": identity_field_metrics.get("known_rank1_accuracy")
        if identity_field
        else None,
        "identity_field_unknown_recall": identity_field_metrics.get("unknown_recall") if identity_field else None,
        "identity_field_false_accept_rate": identity_field_metrics.get("unknown_false_accept_rate")
        if identity_field
        else None,
        "identity_field_operational_accuracy": identity_field_metrics.get("operational_accuracy")
        if identity_field
        else None,
        "identity_field_known_score_mean": identity_field_metrics.get("known_score_mean") if identity_field else None,
        "identity_field_unknown_score_mean": identity_field_metrics.get("unknown_score_mean") if identity_field else None,
        "active_sampling_plan_present": bool(active_sampling),
        "active_sampling_selected_pairs": active_sampling.get("selected_pairs") if active_sampling else None,
        "active_sampling_top_pair": active_top_pairs[0] if active_top_pairs else None,
        "active_sampling_closed_loop_present": bool(active_sampling_closed_loop),
        "active_sampling_closed_loop_target_ids": active_sampling_closed_loop.get("target_ids")
        if active_sampling_closed_loop
        else None,
        "active_sampling_closed_loop_active_delta_mean_margin": active_sampling_closed_loop.get(
            "active_vs_sparse_delta", {}
        ).get("delta_mean_margin")
        if active_sampling_closed_loop
        else None,
        "active_sampling_closed_loop_active_delta_target_mean_margin": active_sampling_closed_loop.get(
            "active_vs_sparse_delta", {}
        ).get("delta_target_mean_margin")
        if active_sampling_closed_loop
        else None,
        "active_sampling_closed_loop_active_delta_review_rate": active_sampling_closed_loop.get(
            "active_vs_sparse_delta", {}
        ).get("delta_review_rate")
        if active_sampling_closed_loop
        else None,
        "active_sampling_closed_loop_control_delta_mean_margin": active_sampling_closed_loop.get(
            "control_vs_sparse_delta", {}
        ).get("delta_mean_margin")
        if active_sampling_closed_loop
        else None,
        "encoder_benchmark_present": bool(encoder_benchmark),
        "encoder_benchmark_comparisons": [
            {
                "input": row.get("input"),
                "encoder": row.get("encoder"),
                "known_rank1_accuracy": row.get("metrics", {}).get("known_rank1_accuracy"),
                "unknown_recall": row.get("metrics", {}).get("unknown_recall"),
                "unknown_false_accept_rate": row.get("metrics", {}).get("unknown_false_accept_rate"),
                "operational_accuracy": row.get("metrics", {}).get("operational_accuracy"),
            }
            for row in encoder_rows
        ],
        "dinov2_check_present": bool(dinov2_check),
        "dinov2_check_torch_cuda_available": dinov2_check.get("torch", {}).get("cuda_available")
        if dinov2_check
        else None,
        "dinov2_check_model_loaded": dinov2_check.get("model_load", {}).get("success")
        if dinov2_check
        else None,
        "dinov2_check_feature_dim": dinov2_check.get("model_load", {}).get("feature_dim")
        if dinov2_check
        else None,
        "dinov2_benchmark_success": dinov2_check.get("benchmark", {}).get("success")
        if dinov2_check
        else None,
        "dinov2_benchmark_comparisons": [
            {
                "input": row.get("input"),
                "encoder": row.get("encoder"),
                "known_rank1_accuracy": row.get("metrics", {}).get("known_rank1_accuracy"),
                "unknown_recall": row.get("metrics", {}).get("unknown_recall"),
                "unknown_false_accept_rate": row.get("metrics", {}).get("unknown_false_accept_rate"),
                "operational_accuracy": row.get("metrics", {}).get("operational_accuracy"),
            }
            for row in dinov2_check.get("benchmark", {}).get("summary", {}).get("comparisons", [])
        ]
        if dinov2_check
        else [],
        "fish_ssl_training_present": bool(fish_ssl_report),
        "fish_ssl_training_samples": fish_ssl_report.get("samples") if fish_ssl_report else None,
        "fish_ssl_training_final_loss": round(float(fish_ssl_report.get("final_loss", 0.0)), 6)
        if fish_ssl_report and fish_ssl_report.get("final_loss") is not None
        else None,
        "fish_ssl_checkpoint_present": (ROOT / "models/fish_ssl_encoder/fish_ssl_encoder.pt").exists(),
        "fish_ssl_eval_present": bool(fish_ssl_eval),
        "fish_ssl_eval_comparisons": [
            {
                "input": row.get("input"),
                "encoder": row.get("encoder"),
                "known_rank1_accuracy": row.get("metrics", {}).get("known_rank1_accuracy"),
                "unknown_recall": row.get("metrics", {}).get("unknown_recall"),
                "unknown_false_accept_rate": row.get("metrics", {}).get("unknown_false_accept_rate"),
                "operational_accuracy": row.get("metrics", {}).get("operational_accuracy"),
            }
            for row in fish_ssl_eval.get("comparisons", [])
        ]
        if fish_ssl_eval
        else [],
        "open_cohort_event_eval_present": bool(open_cohort_events),
        "open_cohort_event_active_accuracy": open_cohort_events.get("active_rank1_accuracy")
        if open_cohort_events
        else None,
        "open_cohort_event_new_unknown_recall": open_cohort_events.get("new_unknown_recall")
        if open_cohort_events
        else None,
        "open_cohort_event_retired_recall": open_cohort_events.get("retired_recall")
        if open_cohort_events
        else None,
        "open_cohort_event_retired_false_accept_rate": open_cohort_events.get("retired_false_accept_rate")
        if open_cohort_events
        else None,
        "open_cohort_event_operational_accuracy": open_cohort_events.get("open_cohort_operational_accuracy")
        if open_cohort_events
        else None,
        "conformal_open_cohort_eval_present": bool(conformal_open_cohort_events),
        "conformal_open_cohort_active_set_coverage": conformal_open_cohort_events.get("active_set_coverage")
        if conformal_open_cohort_events
        else None,
        "conformal_open_cohort_review_rate": conformal_open_cohort_events.get("review_rate")
        if conformal_open_cohort_events
        else None,
        "conformal_open_cohort_unsafe_auto_accept_rate": conformal_open_cohort_events.get(
            "unsafe_auto_accept_rate"
        )
        if conformal_open_cohort_events
        else None,
        "conformal_open_cohort_safe_action_rate": conformal_open_cohort_events.get(
            "open_cohort_safe_action_rate"
        )
        if conformal_open_cohort_events
        else None,
        "open_set_risk_calibration_present": bool(open_set_risk_calibration),
        "open_set_risk_calibration_active_identity_ece": open_set_risk_calibration.get(
            "active_identity_ece"
        )
        if open_set_risk_calibration
        else None,
        "open_set_risk_calibration_active_identity_brier": open_set_risk_calibration.get(
            "active_identity_brier"
        )
        if open_set_risk_calibration
        else None,
        "open_set_risk_calibration_unknown_auroc": open_set_risk_calibration.get("unknown_auroc")
        if open_set_risk_calibration
        else None,
        "open_set_risk_calibration_fpr_at_95_tpr": open_set_risk_calibration.get(
            "open_set_fpr_at_95_tpr"
        )
        if open_set_risk_calibration
        else None,
        "open_set_risk_calibration_mean_conformal_set_size": open_set_risk_calibration.get(
            "mean_conformal_set_size"
        )
        if open_set_risk_calibration
        else None,
        "open_set_risk_calibration_review_rate": open_set_risk_calibration.get("review_rate")
        if open_set_risk_calibration
        else None,
        "online_bayesian_filter_present": bool(online_bayesian_filter),
        "online_bayesian_filter_active_auto_accept_accuracy": online_bayesian_filter.get(
            "active_auto_accept_accuracy"
        )
        if online_bayesian_filter
        else None,
        "online_bayesian_filter_non_active_safe_routing_rate": online_bayesian_filter.get(
            "non_active_safe_routing_rate"
        )
        if online_bayesian_filter
        else None,
        "online_bayesian_filter_unsafe_auto_accept_rate": online_bayesian_filter.get(
            "unsafe_auto_accept_rate"
        )
        if online_bayesian_filter
        else None,
        "online_bayesian_filter_state_updates": online_bayesian_filter.get("state_updates")
        if online_bayesian_filter
        else None,
        "online_bayesian_filter_mean_posterior_margin": online_bayesian_filter.get(
            "mean_posterior_margin"
        )
        if online_bayesian_filter
        else None,
        "nonparametric_open_cohort_present": bool(nonparametric_open_cohort),
        "nonparametric_open_cohort_best_alpha": nonparametric_open_cohort.get("best_alpha", {}).get("alpha")
        if nonparametric_open_cohort
        else None,
        "nonparametric_open_cohort_safe_action_rate": nonparametric_open_cohort.get("best_alpha", {}).get(
            "safe_action_rate"
        )
        if nonparametric_open_cohort
        else None,
        "nonparametric_open_cohort_unsafe_auto_acceptance_rate": nonparametric_open_cohort.get(
            "best_alpha", {}
        ).get("unsafe_auto_acceptance_rate")
        if nonparametric_open_cohort
        else None,
        "nonparametric_open_cohort_new_detection_rate": nonparametric_open_cohort.get("best_alpha", {}).get(
            "new_detection_rate"
        )
        if nonparametric_open_cohort
        else None,
        "longitudinal_growth_adaptation_present": bool(longitudinal_growth),
        "longitudinal_growth_adaptation_months": longitudinal_growth.get("months")
        if longitudinal_growth
        else None,
        "longitudinal_growth_adaptation_static_review_rate": longitudinal_growth.get("static_review_rate")
        if longitudinal_growth
        else None,
        "longitudinal_growth_adaptation_adaptive_review_rate": longitudinal_growth.get(
            "adaptive_review_rate"
        )
        if longitudinal_growth
        else None,
        "longitudinal_growth_adaptation_static_unsafe_auto_accept_rate": longitudinal_growth.get(
            "static_unsafe_auto_accept_rate"
        )
        if longitudinal_growth
        else None,
        "longitudinal_growth_adaptation_adaptive_unsafe_auto_accept_rate": longitudinal_growth.get(
            "adaptive_unsafe_auto_accept_rate"
        )
        if longitudinal_growth
        else None,
        "longitudinal_growth_adaptation_state_updates": longitudinal_growth.get(
            "adaptive_state_updates"
        )
        if longitudinal_growth
        else None,
        "longitudinal_growth_adaptation_month6_adaptive_auto_accept_rate": (
            longitudinal_growth.get("by_month", [{}])[-1].get("adaptive_auto_accept_rate")
            if longitudinal_growth.get("by_month")
            else None
        )
        if longitudinal_growth
        else None,
        "morphometric_fusion_effect_present": bool(morphometric_fusion),
        "morphometric_fusion_raw_visual_rank1_accuracy": morphometric_fusion.get(
            "raw_visual_rank1_accuracy"
        )
        if morphometric_fusion
        else None,
        "morphometric_fusion_visual_prior_rank1_accuracy": morphometric_fusion.get(
            "visual_prior_rank1_accuracy"
        )
        if morphometric_fusion
        else None,
        "morphometric_fusion_full_rank1_accuracy": morphometric_fusion.get(
            "full_fusion_rank1_accuracy"
        )
        if morphometric_fusion
        else None,
        "morphometric_fusion_margin_gain_mean": morphometric_fusion.get(
            "morphometric_margin_gain_mean"
        )
        if morphometric_fusion
        else None,
        "morphometric_fusion_entropy_reduction_mean": morphometric_fusion.get(
            "morphometric_entropy_reduction_mean"
        )
        if morphometric_fusion
        else None,
        "morphometric_fusion_corrected_count": morphometric_fusion.get(
            "corrected_by_morphometrics"
        )
        if morphometric_fusion
        else None,
        "morphometric_fusion_harmed_count": morphometric_fusion.get("harmed_by_morphometrics")
        if morphometric_fusion
        else None,
        "morphometric_ambiguity_challenge_present": bool(morphometric_ambiguity),
        "morphometric_ambiguity_visual_prior_accuracy": morphometric_ambiguity.get(
            "visual_prior_accuracy"
        )
        if morphometric_ambiguity
        else None,
        "morphometric_ambiguity_full_accuracy": morphometric_ambiguity.get("full_fusion_accuracy")
        if morphometric_ambiguity
        else None,
        "morphometric_ambiguity_recovered_rate": morphometric_ambiguity.get(
            "recovered_by_morphometrics_rate"
        )
        if morphometric_ambiguity
        else None,
        "morphometric_ambiguity_harmed_rate": morphometric_ambiguity.get(
            "harmed_by_morphometrics_rate"
        )
        if morphometric_ambiguity
        else None,
        "morphometric_ambiguity_margin_gain_mean": morphometric_ambiguity.get(
            "mean_margin_gain_from_morphometrics"
        )
        if morphometric_ambiguity
        else None,
        "video_identity_eval_present": bool(video_identity),
        "video_identity_idf1": video_identity.get("idf1") if video_identity else None,
        "video_identity_switches_per_hour": video_identity.get("identity_switches_per_hour")
        if video_identity
        else None,
        "video_identity_tracklet_majority_accuracy": video_identity.get("tracklet_majority_accuracy")
        if video_identity
        else None,
        "video_identity_review_required_observation_rate": video_identity.get(
            "review_required_observation_rate"
        )
        if video_identity
        else None,
        "video_identity_per_day_continuity": video_identity.get("per_day_identity_continuity")
        if video_identity
        else None,
        "video_identity_new_discovery_purity": video_identity.get("new_identity_discovery_purity")
        if video_identity
        else None,
        "video_identity_new_discovery_recall": video_identity.get("new_identity_discovery_recall")
        if video_identity
        else None,
        "video_identity_tracklet_new_discovery_purity": video_identity.get(
            "new_identity_discovery_tracklet_purity"
        )
        if video_identity
        else None,
        "video_identity_tracklet_new_discovery_recall": video_identity.get(
            "new_identity_discovery_tracklet_recall"
        )
        if video_identity
        else None,
        "video_identity_event_eval_present": bool(video_identity_event),
        "video_identity_event_idf1": video_identity_event.get("idf1") if video_identity_event else None,
        "video_identity_event_new_discovery_purity": video_identity_event.get("new_identity_discovery_purity")
        if video_identity_event
        else None,
        "video_identity_event_new_discovery_recall": video_identity_event.get("new_identity_discovery_recall")
        if video_identity_event
        else None,
        "video_identity_event_tracklet_new_discovery_purity": video_identity_event.get(
            "new_identity_discovery_tracklet_purity"
        )
        if video_identity_event
        else None,
        "video_identity_event_tracklet_new_discovery_recall": video_identity_event.get(
            "new_identity_discovery_tracklet_recall"
        )
        if video_identity_event
        else None,
        "research_evidence_matrix_present": bool(research_evidence),
        "research_evidence_claims": research_evidence.get("claims") if research_evidence else None,
        "research_evidence_verified_claims": research_evidence.get("verified_claims")
        if research_evidence
        else None,
        "research_evidence_missing_claims": research_evidence.get("missing_claims")
        if research_evidence
        else None,
        "open_cohort_study_validation_present": bool(open_cohort_study),
        "open_cohort_study_file_valid": open_cohort_study.get("valid_files") if open_cohort_study else None,
        "open_cohort_study_protocol_ready": open_cohort_study.get("open_cohort_protocol_ready")
        if open_cohort_study
        else None,
        "open_cohort_study_longitudinal_ready": open_cohort_study.get("longitudinal_ready")
        if open_cohort_study
        else None,
        "open_cohort_study_strong_paper_ready": open_cohort_study.get("strong_paper_ready")
        if open_cohort_study
        else None,
        "open_cohort_collection_plan_present": bool(collection_plan),
        "open_cohort_collection_plan_type": collection_plan.get("plan_type") if collection_plan else None,
        "open_cohort_collection_plan_strong_target": collection_plan.get("readiness_flags", {}).get(
            "strong_open_cohort_paper_target"
        )
        if collection_plan
        else None,
        "open_cohort_collection_plan_planned_identities": collection_plan.get("totals", {}).get(
            "planned_identities"
        )
        if collection_plan
        else None,
        "open_cohort_collection_plan_planned_months": collection_plan.get("totals", {}).get("planned_months")
        if collection_plan
        else None,
        "mask_geometry_validation_present": bool(mask_geometry_validation),
        "mask_geometry_ready": mask_geometry_validation.get("mask_geometry_ready")
        if mask_geometry_validation
        else None,
        "mask_geometry_fraction": mask_geometry_validation.get("mask_geometry_fraction")
        if mask_geometry_validation
        else None,
        "mask_geometry_identity_claim_ready": mask_geometry_validation.get("identity_claim_ready")
        if mask_geometry_validation
        else None,
        "mask_geometry_pseudo_id_warning": mask_geometry_validation.get("pseudo_id_warning")
        if mask_geometry_validation
        else None,
        "manuscript_claim_gate_present": bool(manuscript_claim_gate),
        "manuscript_claim_gate_ready": manuscript_claim_gate.get("claim_gate_ready")
        if manuscript_claim_gate
        else None,
        "manuscript_claim_gate_allowed_claims": manuscript_claim_gate.get("allowed_claims")
        if manuscript_claim_gate
        else None,
        "manuscript_claim_gate_blocked_claims": manuscript_claim_gate.get("blocked_claims")
        if manuscript_claim_gate
        else None,
        "manuscript_claim_gate_real_open_cohort_ready": manuscript_claim_gate.get("real_open_cohort_ready")
        if manuscript_claim_gate
        else None,
        "manuscript_claim_gate_real_longitudinal_ready": manuscript_claim_gate.get("real_longitudinal_ready")
        if manuscript_claim_gate
        else None,
        "manuscript_claim_gate_strong_paper_ready": manuscript_claim_gate.get("strong_paper_ready")
        if manuscript_claim_gate
        else None,
    }


def main() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).exists()]
    lifecycle = check_lifecycle_outputs()
    report = {
        "project_root": str(ROOT),
        "required_files_missing": missing,
        "external_path_hits": scan_external_paths(),
        "standalone_engineering_flow": not missing,
        "open_cohort_lifecycle_outputs": lifecycle,
        "open_cohort_lifecycle_ready": (
            lifecycle.get("closed_loop_pass") is True
            and bool(lifecycle.get("identity_memory_present"))
            and bool(lifecycle.get("identity_dashboard_present"))
            and bool(lifecycle.get("open_cohort_event_eval_present"))
            and bool(lifecycle.get("conformal_open_cohort_eval_present"))
            and bool(lifecycle.get("open_set_risk_calibration_present"))
            and bool(lifecycle.get("online_bayesian_filter_present"))
            and bool(lifecycle.get("nonparametric_open_cohort_present"))
            and bool(lifecycle.get("longitudinal_growth_adaptation_present"))
            and bool(lifecycle.get("morphometric_fusion_effect_present"))
            and bool(lifecycle.get("morphometric_ambiguity_challenge_present"))
            and bool(lifecycle.get("active_sampling_closed_loop_present"))
            and bool(lifecycle.get("video_identity_eval_present"))
            and bool(lifecycle.get("video_identity_event_eval_present"))
            and bool(lifecycle.get("research_evidence_matrix_present"))
            and bool(lifecycle.get("manuscript_claim_gate_present"))
            and lifecycle.get("manuscript_claim_gate_ready") is True
            and (lifecycle.get("research_evidence_claims") or 0) >= 14
            and lifecycle.get("research_evidence_missing_claims") == []
            and lifecycle.get("conformal_open_cohort_unsafe_auto_accept_rate") == 0.0
            and lifecycle.get("online_bayesian_filter_unsafe_auto_accept_rate") == 0.0
            and lifecycle.get("nonparametric_open_cohort_unsafe_auto_acceptance_rate") == 0.0
            and lifecycle.get("longitudinal_growth_adaptation_adaptive_unsafe_auto_accept_rate") == 0.0
        ),
        "cadl_clipreid_backend_adapter_present": (ROOT / "src/fish_industrial/backends/reid_backend.py").exists(),
        "measurement_backend_adapter_present": (ROOT / "src/fish_industrial/backends/measurement_backend.py").exists(),
        "cadl_clipreid_runtime_present": (ROOT / "runtime/cadl_clipreid_runtime.py").exists(),
        "cadl_clipreid_config_present": (ROOT / "configs/cadl_clipreid/cadl_clipreid_market.yml").exists(),
        "full_cadl_clipreid_weights_present": (ROOT / "models/cadl_clipreid/model_best.pth").exists(),
        "full_measurement_weights_present": any((ROOT / "models/fish_measurement").glob("*.pt"))
        if (ROOT / "models/fish_measurement").exists()
        else False,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

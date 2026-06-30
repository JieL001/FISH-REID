from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import write_json


def _read_json(path: str | Path) -> dict[str, Any]:
    path = ROOT / path if not isinstance(path, Path) else path
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return {"_error": "json_decode_failed"}


def _exists(path: str | Path) -> bool:
    path = ROOT / path if not isinstance(path, Path) else path
    return path.exists()


def _metric(payload: dict[str, Any], key: str, default: Any = None) -> Any:
    current: Any = payload
    for part in key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return default
    return current


def _status(*paths: str) -> str:
    return "verified" if all(_exists(path) for path in paths) else "missing_output"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _row(
    claim: str,
    experiment: str,
    output_files: list[str],
    metrics: dict[str, Any],
    scope: str,
    manuscript_use: str,
) -> dict[str, Any]:
    return {
        "claim": claim,
        "experiment": experiment,
        "status": _status(*output_files),
        "output_files": output_files,
        "metrics": metrics,
        "scope": scope,
        "manuscript_use": manuscript_use,
    }


def build_evidence_matrix(output: str | Path) -> dict[str, Any]:
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    closed_loop = _read_json("outputs/closed_loop_validation/continual_closed_loop_report.json")
    open_set = _read_json("outputs/open_set_holdout_eval/open_set_holdout_metrics.json")
    vmf = _read_json("outputs/vmf_open_set_holdout_eval/vmf_open_set_holdout_metrics.json")
    canonical = _read_json("outputs/canonicalization_open_set_eval/canonicalization_open_set_summary.json")
    identity_field = _read_json("outputs/identity_field_open_set_eval/identity_field_open_set_summary.json")
    active_sampling = _read_json("outputs/active_sampling_plan/active_sampling_plan.json")
    active_sampling_closed_loop = _read_json(
        "outputs/active_sampling_closed_loop_eval/active_sampling_closed_loop_summary.json"
    )
    encoder = _read_json("outputs/encoder_open_set_eval/encoder_open_set_summary.json")
    dinov2 = _read_json("outputs/dinov2_encoder_check/dinov2_encoder_check.json")
    fish_ssl = _read_json("outputs/fish_ssl_encoder_eval/encoder_open_set_summary.json")
    open_cohort = _read_json("outputs/open_cohort_event_eval/open_cohort_event_metrics.json")
    conformal = _read_json("outputs/conformal_open_cohort_event_eval/conformal_open_cohort_event_metrics.json")
    risk_calibration = _read_json(
        "outputs/open_set_risk_calibration_eval/open_set_risk_calibration_summary.json"
    )
    online_filter = _read_json("outputs/online_bayesian_filter_eval/online_bayesian_filter_summary.json")
    nonparametric_open_cohort = _read_json(
        "outputs/nonparametric_open_cohort_eval/nonparametric_open_cohort_summary.json"
    )
    longitudinal_growth = _read_json(
        "outputs/longitudinal_growth_adaptation_eval/longitudinal_growth_adaptation_summary.json"
    )
    morph_fusion = _read_json("outputs/morphometric_fusion_effect_eval/morphometric_fusion_summary.json")
    morph_challenge = _read_json(
        "outputs/morphometric_ambiguity_challenge_eval/morphometric_ambiguity_challenge_summary.json"
    )
    video = _read_json("outputs/video_identity_maintenance_eval/video_identity_maintenance_summary.json")
    video_event = _read_json("outputs/video_identity_maintenance_event_eval/video_identity_maintenance_summary.json")
    mask_geometry = _read_json("outputs/mask_geometry_validation/mask_geometry_validation.json")

    rows = [
        _row(
            claim="The system is a closed-loop identity-maintenance workflow, not only one-pass crop classification.",
            experiment="Initial inference -> unknown queue -> reviewed enrollment -> continual gallery update -> second inference.",
            output_files=[
                "outputs/closed_loop_validation/continual_closed_loop_report.json",
                "outputs/identity_memory/identity_memory.json",
            ],
            metrics={
                "closed_loop_pass": closed_loop.get("closed_loop_pass"),
                "after_unknown_observations": _metric(closed_loop, "after.unknown_observations"),
                "new_identities": _metric(closed_loop, "delta.new_identities"),
            },
            scope="Engineering closed-loop demo with reviewed enrollment; not a replacement for real farm trial.",
            manuscript_use="System workflow and continual enrollment evidence.",
        ),
        _row(
            claim="Open-set holdout is handled as unknown rather than forced into a fixed class set.",
            experiment="Remove an identity from the gallery and evaluate known accuracy plus unknown recall.",
            output_files=[
                "outputs/open_set_holdout_eval/open_set_holdout_metrics.json",
                "outputs/vmf_open_set_holdout_eval/vmf_open_set_holdout_metrics.json",
            ],
            metrics={
                "prototype_unknown_recall": open_set.get("unknown_recall"),
                "prototype_false_accept_rate": open_set.get("unknown_false_accept_rate"),
                "vmf_unknown_recall": vmf.get("unknown_recall"),
                "vmf_false_accept_rate": vmf.get("unknown_false_accept_rate"),
            },
            scope="Holdout stress test on current demo/FishReID-style data; not cross-farm open-world proof.",
            manuscript_use="Open-set protocol and probabilistic identity-head comparison.",
        ),
        _row(
            claim="Anatomical canonicalization and identity fields move ReID toward a surface-texture identity model.",
            experiment="Raw vs canonical open-set comparison and canonical texture-field identity matching.",
            output_files=[
                "outputs/canonicalization_open_set_eval/canonicalization_open_set_summary.json",
                "outputs/identity_field_open_set_eval/identity_field_open_set_summary.json",
            ],
            metrics={
                "canonical_exported_images": _metric(canonical, "canonical_manifest.images"),
                "identity_field_known_rank1": _metric(identity_field, "evaluation.metrics.known_rank1_accuracy"),
                "identity_field_unknown_recall": _metric(identity_field, "evaluation.metrics.unknown_recall"),
                "identity_field_false_accept_rate": _metric(
                    identity_field, "evaluation.metrics.unknown_false_accept_rate"
                ),
            },
            scope="Executable prototype using length/body-width keypoints; richer landmark fields can improve it.",
            manuscript_use="Method section for anatomy-canonicalized identity field.",
        ),
        _row(
            claim="CLIP is no longer the only center of the method; encoders are replaceable and can be challenged.",
            experiment="Common open-set protocol over HSV, color-texture, optional DINOv2, and fish-SSL encoders.",
            output_files=["outputs/encoder_open_set_eval/encoder_open_set_summary.json"],
            metrics={
                "encoder_comparisons": len(encoder.get("comparisons", [])) if encoder else None,
                "dinov2_loaded": _metric(dinov2, "model_load.success"),
                "dinov2_benchmark_success": _metric(dinov2, "benchmark.success"),
                "fish_ssl_eval_present": bool(fish_ssl),
            },
            scope="DINOv2/fish-SSL evidence depends on optional model availability and local demo scale.",
            manuscript_use="Encoder baseline section and future domain-SSL direction.",
        ),
        _row(
            claim="Morphometric history contributes to identity inference rather than being a display-only output.",
            experiment="Compare visual-only posterior, full morphometric fusion, and synthetic visual-ambiguity challenge.",
            output_files=[
                "outputs/morphometric_fusion_effect_eval/morphometric_fusion_summary.json",
                "outputs/morphometric_ambiguity_challenge_eval/morphometric_ambiguity_challenge_summary.json",
            ],
            metrics={
                "fusion_margin_gain_mean": morph_fusion.get("morphometric_margin_gain_mean"),
                "fusion_entropy_reduction_mean": morph_fusion.get("morphometric_entropy_reduction_mean"),
                "ambiguity_full_accuracy": morph_challenge.get("full_fusion_accuracy"),
                "ambiguity_recovered_rate": morph_challenge.get("recovered_by_morphometrics_rate"),
                "ambiguity_harmed_rate": morph_challenge.get("harmed_by_morphometrics_rate"),
            },
            scope="Fusion-effect diagnostic plus synthetic near-tie challenge; long-term growth validation still requires real temporal data.",
            manuscript_use="Ablation proving measurement-ReID fusion is not a mechanical concatenation.",
        ),
        _row(
            claim="Open-cohort events support active, new, and retired identities with safe operational routing.",
            experiment="Evaluate active known fish, new unenrolled fish, and retired fish under one event protocol.",
            output_files=["outputs/open_cohort_event_eval/open_cohort_event_metrics.json"],
            metrics={
                "active_accuracy": open_cohort.get("active_rank1_accuracy"),
                "new_unknown_recall": open_cohort.get("new_unknown_recall"),
                "retired_recall": open_cohort.get("retired_recall"),
                "retired_false_accept_rate": open_cohort.get("retired_false_accept_rate"),
            },
            scope="Open-cohort event semantics on available data; not yet multi-month fish turnover.",
            manuscript_use="Core evidence for open-cohort identity maintenance.",
        ),
        _row(
            claim="Conformal risk control routes ambiguous or non-active observations to review instead of unsafe acceptance.",
            experiment="Calibrate active-known conformal sets and evaluate active/new/retired event safety.",
            output_files=["outputs/conformal_open_cohort_event_eval/conformal_open_cohort_event_metrics.json"],
            metrics={
                "active_set_coverage": conformal.get("active_set_coverage"),
                "review_rate": conformal.get("review_rate"),
                "unsafe_auto_accept_rate": conformal.get("unsafe_auto_accept_rate"),
                "safe_action_rate": conformal.get("open_cohort_safe_action_rate"),
            },
            scope="Distribution-free risk-control prototype; larger calibration sets needed for farm deployment.",
            manuscript_use="Risk-controlled decision layer.",
        ),
        _row(
            claim="Open-cohort identity maintenance is evaluated with calibration and rejection-risk metrics, not only accuracy.",
            experiment="Compute active identity ECE/Brier, knownness Brier, unknown AUROC, FPR@95TPR, conformal set size, and review rate.",
            output_files=["outputs/open_set_risk_calibration_eval/open_set_risk_calibration_summary.json"],
            metrics={
                "active_identity_ece": risk_calibration.get("active_identity_ece"),
                "active_identity_brier": risk_calibration.get("active_identity_brier"),
                "knownness_brier": risk_calibration.get("knownness_brier"),
                "unknown_auroc": risk_calibration.get("unknown_auroc"),
                "open_set_fpr_at_95_tpr": risk_calibration.get("open_set_fpr_at_95_tpr"),
                "mean_conformal_set_size": risk_calibration.get("mean_conformal_set_size"),
                "review_rate": risk_calibration.get("review_rate"),
            },
            scope="Risk-calibration metrics on the executable demo event stream; larger calibration cohorts are needed for deployment guarantees.",
            manuscript_use="Risk and calibration metric table replacing pure Rank-1/mAP-only reporting.",
        ),
        _row(
            claim="Each fish is maintained as an online-updated identity state rather than a fixed class label.",
            experiment="Sequential Bayesian filter over open-cohort events, with active-state updates and safe routing for new/retired identities.",
            output_files=["outputs/online_bayesian_filter_eval/online_bayesian_filter_summary.json"],
            metrics={
                "active_auto_accept_accuracy": online_filter.get("active_auto_accept_accuracy"),
                "non_active_safe_routing_rate": online_filter.get("non_active_safe_routing_rate"),
                "unsafe_auto_accept_rate": online_filter.get("unsafe_auto_accept_rate"),
                "state_updates": online_filter.get("state_updates"),
                "mean_posterior_margin": online_filter.get("mean_posterior_margin"),
            },
            scope="Online filter mechanics on a short demo event stream; month-scale temporal adaptation requires longitudinal farm data.",
            manuscript_use="Bayesian open-cohort identity-maintenance layer.",
        ),
        _row(
            claim="New fish are represented as an explicit nonparametric posterior state rather than only a fixed threshold outcome.",
            experiment="Dirichlet-process-style concentration alpha competes with active identity posteriors across active, new, and retired open-cohort events.",
            output_files=[
                "outputs/nonparametric_open_cohort_eval/nonparametric_open_cohort_summary.json",
                "outputs/nonparametric_open_cohort_eval/nonparametric_open_cohort_alpha_sensitivity.csv",
            ],
            metrics={
                "best_alpha": _metric(nonparametric_open_cohort, "best_alpha.alpha"),
                "safe_action_rate": _metric(nonparametric_open_cohort, "best_alpha.safe_action_rate"),
                "unsafe_auto_acceptance_rate": _metric(
                    nonparametric_open_cohort, "best_alpha.unsafe_auto_acceptance_rate"
                ),
                "new_detection_rate": _metric(nonparametric_open_cohort, "best_alpha.new_detection_rate"),
                "mean_new_posterior_new": _metric(
                    nonparametric_open_cohort, "best_alpha.mean_new_posterior_new"
                ),
                "mean_new_posterior_active": _metric(
                    nonparametric_open_cohort, "best_alpha.mean_new_posterior_active"
                ),
            },
            scope="Mechanism evidence on the executable event stream; prospective validation requires real open-cohort data.",
            manuscript_use="Non-exhaustive Bayesian identity inference layer.",
        ),
        _row(
            claim="The identity state can be stress-tested under longitudinal growth and visual drift instead of assuming static fish appearance.",
            experiment="Simulate gradual morphometric growth and visual-score drift, then compare static identity states with online-updated identity states under a risk-gated auto-accept policy.",
            output_files=[
                "outputs/longitudinal_growth_adaptation_eval/longitudinal_growth_adaptation_summary.json"
            ],
            metrics={
                "months": longitudinal_growth.get("months"),
                "monthly_growth_rate": longitudinal_growth.get("monthly_growth_rate"),
                "static_review_rate": longitudinal_growth.get("static_review_rate"),
                "adaptive_review_rate": longitudinal_growth.get("adaptive_review_rate"),
                "static_unsafe_auto_accept_rate": longitudinal_growth.get("static_unsafe_auto_accept_rate"),
                "adaptive_unsafe_auto_accept_rate": longitudinal_growth.get("adaptive_unsafe_auto_accept_rate"),
                "adaptive_state_updates": longitudinal_growth.get("adaptive_state_updates"),
                "month6_adaptive_auto_accept_rate": (
                    longitudinal_growth.get("by_month", [{}])[-1].get("adaptive_auto_accept_rate")
                    if longitudinal_growth.get("by_month")
                    else None
                ),
            },
            scope="Synthetic longitudinal drift stress test on the executable event stream; real month-scale growth, injury recovery, and cross-facility drift require prospective farm data.",
            manuscript_use="Long-term identity-maintenance stress-test section and future longitudinal protocol design.",
        ),
        _row(
            claim="Identity maintenance is evaluated at video/tracklet level, not only crop-level Rank-1.",
            experiment="Aggregate decisions into IDF1, identity switches/hour, per-day continuity, and discovery purity/recall.",
            output_files=[
                "outputs/video_identity_maintenance_eval/video_identity_maintenance_summary.json",
                "outputs/video_identity_maintenance_event_eval/video_identity_maintenance_summary.json",
            ],
            metrics={
                "idf1": video.get("idf1"),
                "switches_per_hour": video.get("identity_switches_per_hour"),
                "event_idf1": video_event.get("idf1"),
                "event_new_discovery_purity": video_event.get("new_identity_discovery_purity"),
                "event_new_discovery_recall": video_event.get("new_identity_discovery_recall"),
            },
            scope="Short demo sequence; the metric code is ready for longer continuous video.",
            manuscript_use="System-level evaluation beyond crop retrieval.",
        ),
        _row(
            claim="Persistent confusion is converted into an active imaging and annotation policy.",
            experiment="Rank pair-level ambiguity, then simulate targeted reference re-imaging against sparse and same-budget control galleries.",
            output_files=[
                "outputs/active_sampling_plan/active_sampling_plan.json",
                "outputs/active_sampling_closed_loop_eval/active_sampling_closed_loop_summary.json",
            ],
            metrics={
                "selected_pairs": active_sampling.get("selected_pairs"),
                "top_pair": (active_sampling.get("top_pairs") or [{}])[0],
                "closed_loop_target_ids": active_sampling_closed_loop.get("target_ids"),
                "active_delta_mean_margin": _metric(
                    active_sampling_closed_loop, "active_vs_sparse_delta.delta_mean_margin"
                ),
                "active_delta_target_mean_margin": _metric(
                    active_sampling_closed_loop, "active_vs_sparse_delta.delta_target_mean_margin"
                ),
                "active_delta_review_rate": _metric(
                    active_sampling_closed_loop, "active_vs_sparse_delta.delta_review_rate"
                ),
                "control_delta_mean_margin": _metric(
                    active_sampling_closed_loop, "control_vs_sparse_delta.delta_mean_margin"
                ),
            },
            scope="Controlled re-imaging simulation using existing data; real active-sensing benefit requires prospective farm re-imaging.",
            manuscript_use="Active data-collection loop extending CADL beyond a loss.",
        ),
        _row(
            claim="Existing detection/measurement archives can be reused for mask-derived geometry without being mistaken for biological identity evidence.",
            experiment="Import COCO polygon instance annotations, preserve segmentation, derive mask area and PCA length/width axes, then validate geometry coverage and pseudo-ID status.",
            output_files=["outputs/mask_geometry_validation/mask_geometry_validation.json"],
            metrics={
                "instances": mask_geometry.get("instances"),
                "mask_geometry_fraction": mask_geometry.get("mask_geometry_fraction"),
                "keypoint_fraction": mask_geometry.get("keypoint_fraction"),
                "mask_geometry_ready": mask_geometry.get("mask_geometry_ready"),
                "identity_claim_ready": mask_geometry.get("identity_claim_ready"),
                "pseudo_id_warning": mask_geometry.get("pseudo_id_warning"),
            },
            scope="Measurement-geometry validation on imported COCO data; it supports measurement/canonicalization demos, not ReID claims without true individual IDs.",
            manuscript_use="Data-conversion and anatomy-field readiness gate.",
        ),
    ]

    csv_rows = []
    for row in rows:
        csv_rows.append(
            {
                "claim": row["claim"],
                "experiment": row["experiment"],
                "status": row["status"],
                "metrics": json.dumps(row["metrics"], ensure_ascii=False),
                "scope": row["scope"],
                "manuscript_use": row["manuscript_use"],
                "output_files": "; ".join(row["output_files"]),
            }
        )
    csv_path = output / "research_evidence_matrix.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    report_path = output / "research_evidence_matrix.md"
    _write_report(report_path, rows)
    summary = {
        "output": str(output),
        "claims": len(rows),
        "verified_claims": sum(1 for row in rows if row["status"] == "verified"),
        "missing_claims": [row["claim"] for row in rows if row["status"] != "verified"],
        "matrix_csv": str(csv_path),
        "matrix_report": str(report_path),
        "rows": rows,
    }
    write_json(output / "research_evidence_matrix.json", summary)
    return summary


def _write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Research Evidence Matrix",
        "",
        "This matrix maps the upgraded open-cohort identity-maintenance narrative to executable evidence.",
        "It separates verified outputs from scope boundaries so the manuscript does not overclaim.",
        "",
        "| Claim | Status | Key metrics | Scope boundary | Manuscript use |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        metrics = "<br>".join(f"`{k}`: {_fmt(v)}" for k, v in row["metrics"].items())
        lines.append(
            "| "
            + " | ".join(
                [
                    row["claim"],
                    row["status"],
                    metrics,
                    row["scope"],
                    row["manuscript_use"],
                ]
            ).replace("\n", " ")
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "outputs/research_evidence_matrix"))
    args = parser.parse_args()
    print(json.dumps(build_evidence_matrix(args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

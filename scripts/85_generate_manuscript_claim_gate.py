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


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return {"_error": "json_decode_failed", "path": str(path)}


def metric(payload: dict[str, Any], key: str, default: Any = None) -> Any:
    current: Any = payload
    for part in key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return default
    return current


def status(condition: bool, allowed_label: str = "allowed") -> str:
    return allowed_label if condition else "not_supported"


def row(
    claim_type: str,
    status_value: str,
    recommended_wording: str,
    evidence: str,
    forbidden_wording: str,
    action_needed: str,
) -> dict[str, str]:
    return {
        "claim_type": claim_type,
        "status": status_value,
        "recommended_wording": recommended_wording,
        "evidence": evidence,
        "forbidden_wording": forbidden_wording,
        "action_needed": action_needed,
    }


def bool_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value)


def build_claim_gate(output: str | Path) -> dict[str, Any]:
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    readiness = read_json(ROOT / "outputs/project_readiness/project_readiness.json")
    if not readiness:
        # check_project_readiness.py usually prints to stdout, so fall back to
        # recomputing the minimal evidence directly from the canonical outputs.
        readiness = {}
    evidence = read_json(ROOT / "outputs/research_evidence_matrix/research_evidence_matrix.json")
    study = read_json(ROOT / "outputs/open_cohort_study_validation/open_cohort_study_report.json")
    mask = read_json(ROOT / "outputs/mask_geometry_validation/mask_geometry_validation.json")
    dinov2 = read_json(ROOT / "outputs/dinov2_encoder_check/dinov2_encoder_check.json")
    fish_ssl = read_json(ROOT / "outputs/fish_ssl_encoder_eval/encoder_open_set_summary.json")
    conformal = read_json(ROOT / "outputs/conformal_open_cohort_event_eval/conformal_open_cohort_event_metrics.json")
    nonparam = read_json(ROOT / "outputs/nonparametric_open_cohort_eval/nonparametric_open_cohort_summary.json")
    online = read_json(ROOT / "outputs/online_bayesian_filter_eval/online_bayesian_filter_summary.json")
    video_event = read_json(ROOT / "outputs/video_identity_maintenance_event_eval/video_identity_maintenance_summary.json")

    evidence_ready = evidence.get("claims", 0) >= 14 and evidence.get("missing_claims") == []
    open_cohort_protocol_ready = bool(study.get("open_cohort_protocol_ready"))
    longitudinal_ready = bool(study.get("longitudinal_ready"))
    strong_paper_ready = bool(study.get("strong_paper_ready"))
    mask_identity_ready = bool(mask.get("identity_claim_ready"))
    mask_geometry_ready = bool(mask.get("mask_geometry_ready"))
    has_dinov2 = bool(metric(dinov2, "benchmark.success"))
    has_fish_ssl = bool(fish_ssl)
    conformal_ready = bool(conformal) and conformal.get("unsafe_auto_accept_rate") == 0.0
    nonparam_ready = bool(nonparam) and metric(nonparam, "best_alpha.safe_action_rate") is not None
    online_ready = bool(online) and online.get("unsafe_auto_accept_rate") == 0.0
    video_ready = bool(video_event)

    rows = [
        row(
            "core framing",
            status(evidence_ready),
            "We reformulate fish individual identification from closed-set crop retrieval into an executable open-cohort identity-maintenance workflow.",
            f"research_evidence_claims={evidence.get('claims')}; missing={evidence.get('missing_claims')}",
            "We have completed real farm-scale open-cohort validation.",
            "Collect and validate prospective open-cohort data before claiming real farm validation.",
        ),
        row(
            "CLIP positioning",
            status(evidence_ready),
            "CLIP/CLIP-ReID is treated as a baseline or replaceable encoder; the method contribution is probabilistic identity maintenance and risk control.",
            "Encoder benchmark and CADL runtime hooks are present in the evidence matrix.",
            "CLIP itself is the central scientific novelty.",
            "Keep CLIP in baseline/encoder comparison tables, not in the main novelty statement.",
        ),
        row(
            "Bayesian identity state",
            status(online_ready),
            "Each fish is maintained as an online-updated visual-morphometric identity state with posterior routing.",
            f"online_filter_present={bool(online)}; unsafe_auto_accept_rate={online.get('unsafe_auto_accept_rate') if online else 'n/a'}",
            "The system proves month-scale stable identity maintenance in farms.",
            "Use real longitudinal data and pass the open-cohort study validator for farm-scale claims.",
        ),
        row(
            "nonparametric new identity",
            status(nonparam_ready),
            "A nonparametric NEW identity state competes with active identity posteriors, supporting new-fish routing in the executable event protocol.",
            f"best_alpha={metric(nonparam, 'best_alpha.alpha')}; safe_action_rate={metric(nonparam, 'best_alpha.safe_action_rate')}",
            "All new individuals can be discovered autonomously in real farms.",
            "Validate on real new/retired fish events with stable biological IDs.",
        ),
        row(
            "conformal risk control",
            status(conformal_ready),
            "Conformal decision sets route ambiguous or non-active observations to review under the executable open-cohort event protocol.",
            f"unsafe_auto_accept_rate={conformal.get('unsafe_auto_accept_rate') if conformal else 'n/a'}; review_rate={conformal.get('review_rate') if conformal else 'n/a'}",
            "The system provides regulatory-grade risk guarantees in deployed farms.",
            "Calibrate on larger farm-specific validation sets before deployment-grade guarantees.",
        ),
        row(
            "anatomy and mask geometry",
            status(mask_geometry_ready),
            "COCO polygon masks can be imported into measurement-ready geometry proxies for anatomy canonicalization and identity-field experiments.",
            f"mask_geometry_ready={mask.get('mask_geometry_ready')}; identity_claim_ready={mask.get('identity_claim_ready')}; pseudo_id_warning={mask.get('pseudo_id_warning')}",
            "Imported COCO category IDs are true biological individual IDs.",
            "Provide stable individual IDs or identity regex before using imported archives for ReID claims.",
        ),
        row(
            "biological identity from imported masks",
            status(mask_identity_ready),
            "The imported mask dataset can support biological identity claims only when stable individual IDs are present.",
            f"identity_claim_ready={mask.get('identity_claim_ready')}; pseudo_id_warning={mask.get('pseudo_id_warning')}",
            "Pseudo/category labels prove individual ReID performance.",
            "Recover true fish IDs or collect identity-labeled data.",
        ),
        row(
            "encoder frontier",
            status(has_dinov2 or has_fish_ssl),
            "DINOv2 and/or fish-domain SSL can be reported as replaceable encoder experiments under the same open-set protocol.",
            f"dinov2_success={has_dinov2}; fish_ssl_eval={has_fish_ssl}",
            "The project has completed a large-scale fish-video foundation-model pretraining study.",
            "Run large-scale fish-video SSL/MAE/DINO pretraining before foundation-model claims.",
        ),
        row(
            "video identity maintenance",
            status(video_ready),
            "The package reports video/tracklet identity metrics such as IDF1, identity switches, discovery purity, and discovery recall.",
            f"event_idf1={video_event.get('idf1') if video_event else 'n/a'}; new_discovery_purity={video_event.get('new_identity_discovery_purity') if video_event else 'n/a'}",
            "The current short demo proves long continuous farm-video deployment.",
            "Evaluate on long continuous videos with ground-truth tracklets.",
        ),
        row(
            "real open-cohort validation",
            status(open_cohort_protocol_ready),
            "Real open-cohort validation may be claimed only after the prospective dataset passes the study validator.",
            f"open_cohort_protocol_ready={open_cohort_protocol_ready}",
            "The current demo proves real open-cohort farm validation.",
            "Collect true new/retired fish events, stable IDs, sessions, cameras, and tracklets.",
        ),
        row(
            "real longitudinal validation",
            status(longitudinal_ready),
            "Real longitudinal appearance/growth adaptation may be claimed only after the study validator reports longitudinal_ready=true.",
            f"longitudinal_ready={longitudinal_ready}",
            "Synthetic drift stress tests prove real multi-month growth robustness.",
            "Collect multi-month data with stable fish IDs and morphometric observations.",
        ),
        row(
            "strong paper dataset readiness",
            status(strong_paper_ready),
            "A strong-paper validation dataset requires open-cohort readiness, longitudinal span, geometry, and at least two tanks.",
            f"strong_paper_ready={strong_paper_ready}",
            "The current package already proves cross-tank or cross-farm generalization.",
            "Collect multiple tanks/farms and pass the strong-paper gate.",
        ),
    ]

    allowed = [r for r in rows if r["status"] == "allowed"]
    blocked = [r for r in rows if r["status"] != "allowed"]
    summary = {
        "output": str(output),
        "allowed_claims": len(allowed),
        "blocked_claims": len(blocked),
        "claim_gate_ready": evidence_ready,
        "real_open_cohort_ready": open_cohort_protocol_ready,
        "real_longitudinal_ready": longitudinal_ready,
        "strong_paper_ready": strong_paper_ready,
        "rows": rows,
    }

    write_json(output / "manuscript_claim_gate.json", summary)
    write_csv(output / "manuscript_claim_gate.csv", rows)
    write_report(output / "manuscript_claim_gate.md", summary)
    return summary


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Manuscript Claim Gate",
        "",
        "This gate translates executable evidence into manuscript-safe language.",
        "It is intentionally conservative: prototype evidence is not treated as real farm validation.",
        "",
        "## Summary",
        "",
        f"- Claim gate ready: `{summary['claim_gate_ready']}`",
        f"- Allowed claim categories: `{summary['allowed_claims']}`",
        f"- Blocked or conditional claim categories: `{summary['blocked_claims']}`",
        f"- Real open-cohort ready: `{summary['real_open_cohort_ready']}`",
        f"- Real longitudinal ready: `{summary['real_longitudinal_ready']}`",
        f"- Strong-paper dataset ready: `{summary['strong_paper_ready']}`",
        "",
        "## Claim Table",
        "",
        "| Claim type | Status | Recommended wording | Evidence | Forbidden wording | Action needed |",
        "|---|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    r["claim_type"],
                    r["status"],
                    r["recommended_wording"],
                    r["evidence"],
                    r["forbidden_wording"],
                    r["action_needed"],
                ]
            ).replace("\n", " ")
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "outputs/manuscript_claim_gate"))
    args = parser.parse_args()
    print(json.dumps(build_claim_gate(args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

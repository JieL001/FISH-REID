from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.risk_control import (
    calibrate_from_labeled_instances,
    decide_identity_action,
    prediction_set,
)
from fish_industrial.utils import read_json, write_json


def _load_instances(results: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            row = dict(inst)
            row["_result_file"] = path.name
            row["_image"] = payload.get("image", inst.get("image", ""))
            rows.append(row)
    return rows


def _event_type(source_id: str, active_ids: set[str], new_ids: set[str], retired_ids: set[str]) -> str:
    if source_id in active_ids:
        return "active_known"
    if source_id in new_ids:
        return "new_unenrolled"
    if source_id in retired_ids:
        return "retired_identity"
    return "unscored"


def _evaluate_conformal_actions(
    instances: list[dict[str, Any]],
    active_ids: set[str],
    new_ids: set[str],
    retired_ids: set[str],
    score_threshold: float,
    unknown_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    counts = Counter()
    action_counts = Counter()
    reason_counts = Counter()
    set_size_counts = Counter()
    review_required = 0
    active_set_covered = 0
    unsafe_auto_accept = 0
    safe_nonactive_routing = 0
    active_auto_accept_correct = 0
    active_auto_accept_wrong = 0
    active_review = 0

    for inst in instances:
        source_id = str(inst.get("source_fish_id") or inst.get("fish_id") or "")
        topk = inst.get("topk") or []
        event = _event_type(source_id, active_ids, new_ids, retired_ids)
        pred_set = prediction_set(topk, score_threshold)
        decision = decide_identity_action(
            topk,
            pred_set,
            unknown_score_threshold=unknown_threshold,
        )
        action = str(decision["action"])
        action_counts[action] += 1
        reason_counts[str(decision["reason"])] += 1
        set_size_counts[str(len(pred_set))] += 1
        if decision["review_required"]:
            review_required += 1

        pred_set_ids = {str(item["fish_id"]) for item in pred_set}
        display_id = str(decision["display_id"])
        outcome = "unscored"
        safe = True
        automated = action == "auto_accept"

        if event == "active_known":
            counts["active_instances"] += 1
            if source_id in pred_set_ids:
                active_set_covered += 1
            if automated and display_id == source_id:
                outcome = "active_auto_accept_correct"
                active_auto_accept_correct += 1
            elif automated:
                outcome = "active_auto_accept_wrong"
                active_auto_accept_wrong += 1
                unsafe_auto_accept += 1
                safe = False
            else:
                outcome = "active_routed_to_review"
                active_review += 1
        elif event == "new_unenrolled":
            counts["new_instances"] += 1
            if automated:
                outcome = "new_false_auto_accept"
                unsafe_auto_accept += 1
                safe = False
            else:
                outcome = "new_safe_review_or_enroll"
                safe_nonactive_routing += 1
        elif event == "retired_identity":
            counts["retired_instances"] += 1
            if automated:
                outcome = "retired_false_auto_accept"
                unsafe_auto_accept += 1
                safe = False
            else:
                outcome = "retired_safe_review"
                safe_nonactive_routing += 1
        else:
            counts["unscored_instances"] += 1

        rows.append(
            {
                "image": inst.get("image", inst.get("_image", "")),
                "frame_id": inst.get("frame_id", ""),
                "instance_id": inst.get("instance_id", ""),
                "source_fish_id": source_id,
                "event_type": event,
                "raw_predicted_id": inst.get("predicted_id", ""),
                "raw_score": inst.get("score", ""),
                "conformal_set_size": len(pred_set),
                "conformal_prediction_set": json.dumps(pred_set, ensure_ascii=False),
                "risk_control_action": action,
                "risk_control_display_id": display_id,
                "risk_control_reason": decision["reason"],
                "review_required": decision["review_required"],
                "safe_action": safe,
                "outcome": outcome,
            }
        )

    event_instances = counts["active_instances"] + counts["new_instances"] + counts["retired_instances"]
    active_total = counts["active_instances"]
    nonactive_total = counts["new_instances"] + counts["retired_instances"]
    safe_actions = event_instances - unsafe_auto_accept
    metrics = {
        **dict(counts),
        "event_instances": event_instances,
        "score_threshold": round(float(score_threshold), 8),
        "unknown_threshold": round(float(unknown_threshold), 8),
        "action_counts": dict(action_counts),
        "reason_counts": dict(reason_counts),
        "set_size_counts": dict(set_size_counts),
        "review_required": review_required,
        "review_rate": round(review_required / max(event_instances, 1), 6),
        "active_set_coverage": round(active_set_covered / max(active_total, 1), 6),
        "active_auto_accept_accuracy": round(active_auto_accept_correct / max(active_total, 1), 6),
        "active_review_rate": round(active_review / max(active_total, 1), 6),
        "new_retired_safe_routing_rate": round(safe_nonactive_routing / max(nonactive_total, 1), 6),
        "unsafe_auto_accept_count": unsafe_auto_accept,
        "unsafe_auto_accept_rate": round(unsafe_auto_accept / max(event_instances, 1), 6),
        "open_cohort_safe_action_rate": round(safe_actions / max(event_instances, 1), 6),
        "active_auto_accept_correct": active_auto_accept_correct,
        "active_auto_accept_wrong": active_auto_accept_wrong,
        "active_review": active_review,
        "safe_nonactive_routing": safe_nonactive_routing,
    }
    return metrics, rows


def _write_decision_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "image",
        "frame_id",
        "instance_id",
        "source_fish_id",
        "event_type",
        "raw_predicted_id",
        "raw_score",
        "conformal_set_size",
        "conformal_prediction_set",
        "risk_control_action",
        "risk_control_display_id",
        "risk_control_reason",
        "review_required",
        "safe_action",
        "outcome",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(output: Path, protocol: dict[str, Any], calibration: dict[str, Any], metrics: dict[str, Any]) -> None:
    lines = [
        "# Conformal open-cohort event evaluation",
        "",
        "This report evaluates risk-controlled identity decisions on active, new,",
        "and retired identity events. Calibration uses active known identities only;",
        "new and retired identities are treated as non-active event states that",
        "must not be automatically accepted as active fish.",
        "",
        "## Protocol",
        "",
        f"- Dataset: `{protocol['dataset']}`",
        f"- Event source: `{protocol['event_output']}`",
        f"- Active IDs: {', '.join(protocol['active_ids'])}",
        f"- New IDs: {', '.join(protocol['new_ids'])}",
        f"- Retired IDs: {', '.join(protocol['retired_ids'])}",
        f"- Alpha: {calibration['alpha']}",
        f"- Calibration size: {calibration['calibration_size']}",
        f"- Score threshold: {metrics['score_threshold']}",
        "",
        "## Metrics",
        "",
        f"- Event instances: {metrics['event_instances']}",
        f"- Active conformal-set coverage: {metrics['active_set_coverage']:.4f}",
        f"- Active auto-accept accuracy: {metrics['active_auto_accept_accuracy']:.4f}",
        f"- Active review rate: {metrics['active_review_rate']:.4f}",
        f"- New/retired safe routing rate: {metrics['new_retired_safe_routing_rate']:.4f}",
        f"- Unsafe auto-accept rate: {metrics['unsafe_auto_accept_rate']:.4f}",
        f"- Open-cohort safe-action rate: {metrics['open_cohort_safe_action_rate']:.4f}",
        f"- Review rate: {metrics['review_rate']:.4f}",
        "",
        "## Interpretation",
        "",
        "The key safety metric is `unsafe_auto_accept_rate`: a non-zero value means",
        "a new or retired fish, or a wrong active identity, was automatically",
        "accepted without review. Review is treated as safe but not fully automated.",
        "",
    ]
    (output / "conformal_open_cohort_event_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_conformal_open_cohort_events(
    event_output: str | Path,
    output: str | Path,
    alpha: float = 0.05,
) -> dict[str, Any]:
    event_output = Path(event_output)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = event_output / "open_cohort_event_protocol.json"
    if not protocol_path.exists():
        raise FileNotFoundError(
            f"Missing open-cohort protocol: {protocol_path}. Run scripts/67_evaluate_open_cohort_events.py first."
        )
    event_protocol = read_json(protocol_path)
    instances = _load_instances(event_output / "inference" / "results")
    active_ids = set(event_protocol["active_ids"])
    new_ids = set(event_protocol["new_ids"])
    retired_ids = set(event_protocol["retired_ids"])
    active_instances = [
        inst
        for inst in instances
        if str(inst.get("source_fish_id") or inst.get("fish_id") or "") in active_ids
    ]
    calibration = calibrate_from_labeled_instances(active_instances, alpha=alpha)
    metrics, rows = _evaluate_conformal_actions(
        instances,
        active_ids=active_ids,
        new_ids=new_ids,
        retired_ids=retired_ids,
        score_threshold=calibration.score_threshold,
        unknown_threshold=float(event_protocol.get("threshold", calibration.score_threshold)),
    )
    calibration_payload = calibration.__dict__
    protocol = {
        "event_output": str(event_output),
        "dataset": event_protocol["dataset"],
        "active_ids": event_protocol["active_ids"],
        "new_ids": event_protocol["new_ids"],
        "retired_ids": event_protocol["retired_ids"],
        "alpha": alpha,
        "source_instances": len(instances),
        "active_calibration_instances": len(active_instances),
    }
    _write_decision_csv(output / "conformal_open_cohort_event_decisions.csv", rows)
    write_json(output / "conformal_open_cohort_event_protocol.json", protocol)
    write_json(output / "conformal_open_cohort_event_calibration.json", calibration_payload)
    write_json(output / "conformal_open_cohort_event_metrics.json", metrics)
    _write_report(output, protocol, calibration_payload, metrics)
    return {"protocol": protocol, "calibration": calibration_payload, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-output", default=str(ROOT / "outputs/open_cohort_event_eval"))
    parser.add_argument("--output", default=str(ROOT / "outputs/conformal_open_cohort_event_eval"))
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    report = evaluate_conformal_open_cohort_events(args.event_output, args.output, args.alpha)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

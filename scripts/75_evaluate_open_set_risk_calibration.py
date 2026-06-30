from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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


def _top1(inst: dict[str, Any]) -> tuple[str, float]:
    topk = inst.get("topk") or []
    if topk:
        item = topk[0]
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        return str(item.get("fish_id") or inst.get("predicted_id") or "UNKNOWN"), score
    try:
        score = float(inst.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    return str(inst.get("predicted_id") or "UNKNOWN"), score


def _auc(positive_scores: list[float], negative_scores: list[float]) -> float | None:
    if not positive_scores or not negative_scores:
        return None
    wins = 0.0
    total = 0
    for ps in positive_scores:
        for ns in negative_scores:
            total += 1
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / max(total, 1), 6)


def _ece(confidences: list[float], correctness: list[int], bins: int) -> float | None:
    if not confidences or not correctness or len(confidences) != len(correctness):
        return None
    total = len(confidences)
    value = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        if i == bins - 1:
            idx = [j for j, c in enumerate(confidences) if lo <= c <= hi]
        else:
            idx = [j for j, c in enumerate(confidences) if lo <= c < hi]
        if not idx:
            continue
        avg_conf = sum(confidences[j] for j in idx) / len(idx)
        avg_acc = sum(correctness[j] for j in idx) / len(idx)
        value += (len(idx) / total) * abs(avg_conf - avg_acc)
    return round(value, 6)


def _brier(probabilities: list[float], labels: list[int]) -> float | None:
    if not probabilities or not labels or len(probabilities) != len(labels):
        return None
    return round(sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels), 6)


def _fpr_at_tpr(
    positive_scores: list[float],
    negative_scores: list[float],
    target_tpr: float = 0.95,
) -> dict[str, float | None]:
    if not positive_scores or not negative_scores:
        return {"threshold": None, "tpr": None, "fpr": None}
    candidates = sorted(set(positive_scores + negative_scores), reverse=True)
    best: dict[str, float | None] | None = None
    for threshold in candidates:
        tpr = sum(score >= threshold for score in positive_scores) / len(positive_scores)
        fpr = sum(score >= threshold for score in negative_scores) / len(negative_scores)
        if tpr >= target_tpr:
            candidate = {
                "threshold": round(float(threshold), 6),
                "tpr": round(float(tpr), 6),
                "fpr": round(float(fpr), 6),
            }
            if best is None or (candidate["fpr"] is not None and candidate["fpr"] < best["fpr"]):
                best = candidate
    return best or {"threshold": None, "tpr": None, "fpr": None}


def _read_conformal_decisions(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.exists():
        return {}
    out: dict[tuple[str, str], dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (str(row.get("image") or ""), str(row.get("instance_id") or ""))
            out[key] = row
    return out


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "image",
        "frame_id",
        "instance_id",
        "source_fish_id",
        "event_type",
        "top1_id",
        "top1_score",
        "unknown_score",
        "active_correct",
        "knownness_label",
        "risk_control_action",
        "risk_control_set_size",
        "review_required",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(output: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Open-set risk calibration evaluation",
        "",
        "This report adds calibration and open-set risk metrics to the open-cohort",
        "identity-maintenance demo. It is intended to complement Rank-1/mAP-style",
        "metrics with uncertainty, rejection, and review-burden evidence.",
        "",
        "## Core metrics",
        "",
        f"- Event instances: {summary['event_instances']}",
        f"- Active identity ECE: {summary['active_identity_ece']}",
        f"- Active identity Brier: {summary['active_identity_brier']}",
        f"- Knownness ECE: {summary['knownness_ece']}",
        f"- Knownness Brier: {summary['knownness_brier']}",
        f"- Unknown AUROC: {summary['unknown_auroc']}",
        f"- Known AUROC: {summary['known_auroc']}",
        f"- Open-set FPR@95TPR: {summary['open_set_fpr_at_95_tpr']}",
        f"- Average conformal set size: {summary['mean_conformal_set_size']}",
        f"- Review rate: {summary['review_rate']}",
        "",
        "## Scope boundary",
        "",
        "These metrics are computed on the executable open-cohort demo event stream.",
        "They verify that the pipeline exports the risk-control quantities required",
        "for an open-cohort identity-maintenance study, but they do not replace",
        "prospective multi-month farm calibration.",
        "",
    ]
    (output / "open_set_risk_calibration_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_open_set_risk_calibration(
    event_output: str | Path,
    conformal_output: str | Path,
    output: str | Path,
    bins: int = 10,
) -> dict[str, Any]:
    event_output = Path(event_output)
    conformal_output = Path(conformal_output)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    protocol_path = event_output / "open_cohort_event_protocol.json"
    if not protocol_path.exists():
        raise FileNotFoundError(f"Missing open-cohort protocol: {protocol_path}")
    protocol = read_json(protocol_path)
    instances = _load_instances(event_output / "inference" / "results")
    conformal_rows = _read_conformal_decisions(
        conformal_output / "conformal_open_cohort_event_decisions.csv"
    )

    active_ids = set(protocol.get("active_ids", []))
    new_ids = set(protocol.get("new_ids", []))
    retired_ids = set(protocol.get("retired_ids", []))

    rows: list[dict[str, Any]] = []
    active_conf: list[float] = []
    active_correct: list[int] = []
    knownness_prob: list[float] = []
    knownness_label: list[int] = []
    active_scores: list[float] = []
    nonactive_scores: list[float] = []
    unknown_positive_scores: list[float] = []
    unknown_negative_scores: list[float] = []
    conformal_sizes: list[float] = []
    review_flags: list[int] = []

    for inst in instances:
        source_id = str(inst.get("source_fish_id") or inst.get("fish_id") or "")
        event = _event_type(source_id, active_ids, new_ids, retired_ids)
        if event == "unscored":
            continue
        top1_id, top1_score = _top1(inst)
        top1_score = max(0.0, min(1.0, float(top1_score)))
        unknown_score = 1.0 - top1_score
        is_active = int(event == "active_known")
        is_correct = int(is_active and top1_id == source_id)

        knownness_prob.append(top1_score)
        knownness_label.append(is_active)
        if is_active:
            active_conf.append(top1_score)
            active_correct.append(is_correct)
            active_scores.append(top1_score)
            unknown_negative_scores.append(unknown_score)
        else:
            nonactive_scores.append(top1_score)
            unknown_positive_scores.append(unknown_score)

        ckey = (str(inst.get("image") or inst.get("_image") or ""), str(inst.get("instance_id") or ""))
        crow = conformal_rows.get(ckey, {})
        try:
            set_size = float(crow.get("conformal_set_size", "nan"))
        except ValueError:
            set_size = math.nan
        if not math.isnan(set_size):
            conformal_sizes.append(set_size)
        review = str(crow.get("review_required", "")).lower() in {"true", "1", "yes"}
        review_flags.append(int(review))

        rows.append(
            {
                "image": inst.get("image", inst.get("_image", "")),
                "frame_id": inst.get("frame_id", ""),
                "instance_id": inst.get("instance_id", ""),
                "source_fish_id": source_id,
                "event_type": event,
                "top1_id": top1_id,
                "top1_score": round(top1_score, 6),
                "unknown_score": round(unknown_score, 6),
                "active_correct": is_correct if is_active else "",
                "knownness_label": is_active,
                "risk_control_action": crow.get("risk_control_action", ""),
                "risk_control_set_size": crow.get("conformal_set_size", ""),
                "review_required": review,
            }
        )

    fpr95 = _fpr_at_tpr(active_scores, nonactive_scores, target_tpr=0.95)
    summary = {
        "event_output": str(event_output),
        "conformal_output": str(conformal_output),
        "output": str(output),
        "bins": bins,
        "event_instances": len(rows),
        "active_instances": len(active_scores),
        "nonactive_instances": len(nonactive_scores),
        "active_identity_ece": _ece(active_conf, active_correct, bins=bins),
        "active_identity_brier": _brier(active_conf, active_correct),
        "knownness_ece": _ece(knownness_prob, knownness_label, bins=bins),
        "knownness_brier": _brier(knownness_prob, knownness_label),
        "unknown_auroc": _auc(unknown_positive_scores, unknown_negative_scores),
        "known_auroc": _auc(active_scores, nonactive_scores),
        "open_set_fpr_at_95_tpr": fpr95["fpr"],
        "open_set_threshold_at_95_tpr": fpr95["threshold"],
        "open_set_empirical_tpr_at_threshold": fpr95["tpr"],
        "mean_conformal_set_size": _mean(conformal_sizes),
        "review_rate": _mean([float(v) for v in review_flags]),
        "mean_active_score": _mean(active_scores),
        "mean_nonactive_score": _mean(nonactive_scores),
        "scope_note": (
            "Risk-calibration metrics on the executable demo event stream; "
            "prospective farm deployment needs a larger calibration set."
        ),
        "outputs": {
            "summary_json": str(output / "open_set_risk_calibration_summary.json"),
            "decision_csv": str(output / "open_set_risk_calibration_decisions.csv"),
            "report": str(output / "open_set_risk_calibration_report.md"),
        },
    }

    _write_rows(output / "open_set_risk_calibration_decisions.csv", rows)
    write_json(output / "open_set_risk_calibration_summary.json", summary)
    _write_report(output, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-output", default=str(ROOT / "outputs/open_cohort_event_eval"))
    parser.add_argument(
        "--conformal-output",
        default=str(ROOT / "outputs/conformal_open_cohort_event_eval"),
    )
    parser.add_argument("--output", default=str(ROOT / "outputs/open_set_risk_calibration_eval"))
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()
    summary = evaluate_open_set_risk_calibration(
        event_output=args.event_output,
        conformal_output=args.conformal_output,
        output=args.output,
        bins=args.bins,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

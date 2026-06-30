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

from fish_industrial.nonparametric_identity import (  # noqa: E402
    NonparametricIdentityConfig,
    decide_nonparametric_action,
    identity_priors_from_payload,
    nonparametric_identity_posterior,
)
from fish_industrial.utils import read_json, write_json  # noqa: E402


def _iter_instances(results: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            row = dict(inst)
            row["_result_file"] = path.name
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


def _evaluate_for_alpha(
    instances: list[dict[str, Any]],
    priors: dict[str, Any],
    active_ids: set[str],
    new_ids: set[str],
    retired_ids: set[str],
    config: NonparametricIdentityConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    counts = Counter()
    decisions: list[dict[str, Any]] = []
    new_posteriors_by_event: dict[str, list[float]] = {
        "active_known": [],
        "new_unenrolled": [],
        "retired_identity": [],
    }
    for inst in instances:
        source_id = str(inst.get("source_fish_id") or "")
        event_type = _event_type(source_id, active_ids, new_ids, retired_ids)
        if event_type == "unscored":
            counts["unscored"] += 1
            continue
        posterior = nonparametric_identity_posterior(inst, priors, config)
        action = decide_nonparametric_action(posterior, config)
        display_id = str(action.get("display_id") or "UNKNOWN")
        new_posterior = float(action.get("new_posterior") or 0.0)
        new_posteriors_by_event[event_type].append(new_posterior)

        counts[f"{event_type}_instances"] += 1
        counts[f"action_{action['action']}"] += 1
        safe = False
        unsafe = False
        if event_type == "active_known":
            safe = action["action"] == "auto_accept_active_identity" and display_id == source_id
            unsafe = action["action"] == "auto_accept_active_identity" and display_id != source_id
            if action["action"] != "auto_accept_active_identity":
                counts["active_routed_to_review"] += 1
        elif event_type == "new_unenrolled":
            safe = action["action"] != "auto_accept_active_identity"
            unsafe = action["action"] == "auto_accept_active_identity"
        elif event_type == "retired_identity":
            safe = action["action"] != "auto_accept_active_identity"
            unsafe = action["action"] == "auto_accept_active_identity"
        counts["safe_actions"] += int(safe)
        counts["unsafe_auto_acceptance"] += int(unsafe)
        if event_type == "active_known" and safe:
            counts["active_correct_auto_accept"] += 1
        if event_type == "new_unenrolled" and action["action"] == "enroll_or_review_new_identity":
            counts["new_detected_by_dp_prior"] += 1
        if event_type == "retired_identity" and action["action"] != "auto_accept_active_identity":
            counts["retired_safely_routed"] += 1

        top = posterior[0] if posterior else {}
        decisions.append(
            {
                "alpha": config.alpha,
                "image": inst.get("image", ""),
                "frame_id": inst.get("frame_id", ""),
                "instance_id": inst.get("instance_id", ""),
                "source_fish_id": source_id,
                "event_type": event_type,
                "action": action["action"],
                "display_id": display_id,
                "safe_action": int(safe),
                "unsafe_auto_accept": int(unsafe),
                "new_posterior": round(new_posterior, 8),
                "top_state": top.get("state", ""),
                "top_fish_id": top.get("fish_id", ""),
                "top_posterior": top.get("posterior", ""),
                "posterior_json": json.dumps(posterior[:5], ensure_ascii=False),
            }
        )

    event_instances = (
        counts["active_known_instances"]
        + counts["new_unenrolled_instances"]
        + counts["retired_identity_instances"]
    )
    active_total = counts["active_known_instances"]
    new_total = counts["new_unenrolled_instances"]
    retired_total = counts["retired_identity_instances"]
    metrics = {
        "alpha": config.alpha,
        "event_instances": event_instances,
        "active_instances": active_total,
        "new_instances": new_total,
        "retired_instances": retired_total,
        "safe_action_rate": round(counts["safe_actions"] / max(event_instances, 1), 6),
        "unsafe_auto_acceptance_rate": round(counts["unsafe_auto_acceptance"] / max(event_instances, 1), 6),
        "active_auto_accept_accuracy": round(counts["active_correct_auto_accept"] / max(active_total, 1), 6),
        "active_review_rate": round(counts["active_routed_to_review"] / max(active_total, 1), 6),
        "new_detection_rate": round(counts["new_detected_by_dp_prior"] / max(new_total, 1), 6),
        "retired_safe_routing_rate": round(counts["retired_safely_routed"] / max(retired_total, 1), 6),
        "auto_accept_rate": round(counts["action_auto_accept_active_identity"] / max(event_instances, 1), 6),
        "review_or_enroll_rate": round(
            (counts["action_manual_review"] + counts["action_enroll_or_review_new_identity"])
            / max(event_instances, 1),
            6,
        ),
        "mean_new_posterior_active": _mean(new_posteriors_by_event["active_known"]),
        "mean_new_posterior_new": _mean(new_posteriors_by_event["new_unenrolled"]),
        "mean_new_posterior_retired": _mean(new_posteriors_by_event["retired_identity"]),
    }
    return metrics, decisions


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _select_best_alpha(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(
        rows,
        key=lambda row: (
            float(row["unsafe_auto_acceptance_rate"]),
            -float(row["safe_action_rate"]),
            -float(row["active_auto_accept_accuracy"]),
            float(row["review_or_enroll_rate"]),
        ),
    )[0]


def _write_report(output: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Nonparametric open-cohort identity evaluation",
        "",
        "This experiment adds an explicit Dirichlet-process-style new-identity",
        "state to the open-cohort posterior. Known fish compete with a `NEW`",
        "state controlled by concentration parameter alpha, so the system is not",
        "forced into a fixed K-class identity set.",
        "",
        "## Best alpha",
        "",
    ]
    best = summary["best_alpha"]
    for key, value in best.items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Alpha sensitivity", "", "| alpha | safe action | unsafe auto-accept | active auto-accept | new detection | retired safe | review/enroll |", "|---:|---:|---:|---:|---:|---:|---:|"])
    for row in summary["alpha_sensitivity"]:
        lines.append(
            "| {alpha} | {safe_action_rate:.4f} | {unsafe_auto_acceptance_rate:.4f} | "
            "{active_auto_accept_accuracy:.4f} | {new_detection_rate:.4f} | "
            "{retired_safe_routing_rate:.4f} | {review_or_enroll_rate:.4f} |".format(**row)
        )
    lines.extend(["", "## Scope", ""])
    lines.append(
        "This is mechanism evidence on the current open-cohort event stream. "
        "It validates the non-exhaustive posterior layer, not multi-farm deployment."
    )
    lines.append("")
    (output / "nonparametric_open_cohort_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_nonparametric_open_cohort(
    results: str | Path,
    event_protocol: str | Path,
    priors_path: str | Path,
    output: str | Path,
    alphas: list[float],
    visual_weight: float = 8.0,
    morphometric_weight: float = 0.75,
    prior_weight: float = 0.25,
    novelty_weight: float = 6.0,
    auto_accept_posterior: float = 0.90,
    new_posterior_threshold: float = 0.55,
    min_margin: float = 0.15,
    max_new_posterior_for_accept: float = 0.25,
) -> dict[str, Any]:
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    results = Path(results)
    protocol = read_json(event_protocol)
    active_ids = set(protocol.get("active_ids") or [])
    new_ids = set(protocol.get("new_ids") or [])
    retired_ids = set(protocol.get("retired_ids") or [])
    priors_payload = read_json(priors_path)
    priors = identity_priors_from_payload(priors_payload, active_ids=active_ids)
    instances = _iter_instances(results)
    alpha_rows: list[dict[str, Any]] = []
    all_decisions: list[dict[str, Any]] = []
    for alpha in alphas:
        config = NonparametricIdentityConfig(
            alpha=alpha,
            visual_weight=visual_weight,
            morphometric_weight=morphometric_weight,
            prior_weight=prior_weight,
            novelty_weight=novelty_weight,
            auto_accept_posterior=auto_accept_posterior,
            new_posterior_threshold=new_posterior_threshold,
            min_margin=min_margin,
            max_new_posterior_for_accept=max_new_posterior_for_accept,
        )
        metrics, decisions = _evaluate_for_alpha(instances, priors, active_ids, new_ids, retired_ids, config)
        alpha_rows.append(metrics)
        all_decisions.extend(decisions)
    best = _select_best_alpha(alpha_rows)
    summary = {
        "experiment": "nonparametric_open_cohort_identity",
        "results": str(results),
        "event_protocol": str(event_protocol),
        "priors": str(priors_path),
        "active_ids": sorted(active_ids),
        "new_ids": sorted(new_ids),
        "retired_ids": sorted(retired_ids),
        "registered_active_priors": sorted(priors),
        "alpha_sensitivity": alpha_rows,
        "best_alpha": best,
        "config": {
            "visual_weight": visual_weight,
            "morphometric_weight": morphometric_weight,
            "prior_weight": prior_weight,
            "novelty_weight": novelty_weight,
            "auto_accept_posterior": auto_accept_posterior,
            "new_posterior_threshold": new_posterior_threshold,
            "min_margin": min_margin,
            "max_new_posterior_for_accept": max_new_posterior_for_accept,
        },
        "scope_note": (
            "Dirichlet-process-style new-identity posterior on the executable event stream; "
            "prospective validation still requires real open-cohort collection."
        ),
    }
    write_json(output / "nonparametric_open_cohort_summary.json", summary)
    _write_csv(output / "nonparametric_open_cohort_alpha_sensitivity.csv", alpha_rows)
    _write_csv(output / "nonparametric_open_cohort_decisions.csv", all_decisions)
    _write_report(output, summary)
    return summary


def _parse_alpha_list(text: str) -> list[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("At least one alpha value is required.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/open_cohort_event_eval/inference/results")
    parser.add_argument(
        "--event-protocol",
        default="outputs/open_cohort_event_eval/open_cohort_event_protocol.json",
    )
    parser.add_argument("--priors", default="outputs/morphometric_identity_priors/morphometric_identity_priors.json")
    parser.add_argument("--output", default="outputs/nonparametric_open_cohort_eval")
    parser.add_argument("--alphas", default="0.1,0.3,1.0,3.0,10.0")
    parser.add_argument("--visual-weight", type=float, default=8.0)
    parser.add_argument("--morphometric-weight", type=float, default=0.75)
    parser.add_argument("--prior-weight", type=float, default=0.25)
    parser.add_argument("--novelty-weight", type=float, default=6.0)
    parser.add_argument("--auto-accept-posterior", type=float, default=0.90)
    parser.add_argument("--new-posterior-threshold", type=float, default=0.55)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--max-new-posterior-for-accept", type=float, default=0.25)
    args = parser.parse_args()
    report = evaluate_nonparametric_open_cohort(
        results=args.results,
        event_protocol=args.event_protocol,
        priors_path=args.priors,
        output=args.output,
        alphas=_parse_alpha_list(args.alphas),
        visual_weight=args.visual_weight,
        morphometric_weight=args.morphometric_weight,
        prior_weight=args.prior_weight,
        novelty_weight=args.novelty_weight,
        auto_accept_posterior=args.auto_accept_posterior,
        new_posterior_threshold=args.new_posterior_threshold,
        min_margin=args.min_margin,
        max_new_posterior_for_accept=args.max_new_posterior_for_accept,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

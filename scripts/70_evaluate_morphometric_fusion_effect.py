from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.bayesian_identity import IdentityPrior, posterior_for_instance
from fish_industrial.utils import read_json, write_json


def _load_priors(path: Path) -> dict[str, IdentityPrior]:
    payload = read_json(path)
    priors = {}
    for fish_id, raw in payload.get("priors", {}).items():
        priors[str(fish_id)] = IdentityPrior(
            fish_id=str(fish_id),
            observations=int(raw.get("observations") or 1),
            traits=raw.get("traits") or {},
        )
    return priors


def _true_id(inst: dict[str, Any]) -> str:
    for key in ("source_fish_id", "fish_id", "true_id", "reid_id"):
        value = inst.get(key)
        if value not in (None, "", "UNKNOWN"):
            return str(value)
    return ""


def _topk_id(topk: list[dict[str, Any]]) -> str:
    if not topk:
        return "UNKNOWN"
    return str(topk[0].get("fish_id") or topk[0].get("id") or "UNKNOWN")


def _topk_score(topk: list[dict[str, Any]], index: int) -> float:
    if index >= len(topk):
        return 0.0
    try:
        return float(topk[index].get("score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _posterior_top_id(posterior: list[dict[str, Any]]) -> str:
    return str(posterior[0].get("fish_id", "UNKNOWN")) if posterior else "UNKNOWN"


def _posterior_value(posterior: list[dict[str, Any]], index: int) -> float:
    if index >= len(posterior):
        return 0.0
    try:
        return float(posterior[index].get("posterior", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _posterior_margin(posterior: list[dict[str, Any]]) -> float:
    return _posterior_value(posterior, 0) - _posterior_value(posterior, 1)


def _posterior_entropy(posterior: list[dict[str, Any]]) -> float:
    entropy = 0.0
    for item in posterior:
        p = _posterior_value([item], 0)
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


def _mean_or_none(values: list[float]) -> float | None:
    return round(float(mean(values)), 6) if values else None


def _rate(count: int, denom: int) -> float | None:
    return round(float(count) / denom, 6) if denom else None


def _round(value: float | None) -> float | None:
    return round(float(value), 6) if value is not None else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_morphometric_fusion_effect(
    results: str | Path,
    priors: str | Path,
    output: str | Path,
    visual_weight: float = 8.0,
    morphometric_weight: float = 1.0,
    prior_weight: float = 0.25,
) -> dict[str, Any]:
    results = Path(results)
    priors = Path(priors)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    prior_map = _load_priors(priors)
    rows: list[dict[str, Any]] = []
    pair_counts: Counter[str] = Counter()

    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            true_id = _true_id(inst)
            if not true_id:
                continue
            topk = inst.get("topk") or []
            raw_visual_id = str(inst.get("predicted_id") or _topk_id(topk))
            raw_visual_score = _topk_score(topk, 0)
            raw_visual_margin = raw_visual_score - _topk_score(topk, 1)

            visual_prior = posterior_for_instance(
                inst,
                prior_map,
                visual_weight=visual_weight,
                morphometric_weight=0.0,
                prior_weight=prior_weight,
            )
            full = posterior_for_instance(
                inst,
                prior_map,
                visual_weight=visual_weight,
                morphometric_weight=morphometric_weight,
                prior_weight=prior_weight,
            )
            visual_prior_id = _posterior_top_id(visual_prior)
            full_id = _posterior_top_id(full)
            visual_prior_margin = _posterior_margin(visual_prior)
            full_margin = _posterior_margin(full)
            visual_prior_entropy = _posterior_entropy(visual_prior)
            full_entropy = _posterior_entropy(full)
            changed = visual_prior_id != full_id
            corrected = visual_prior_id != true_id and full_id == true_id
            harmed = visual_prior_id == true_id and full_id != true_id
            raw_corrected = raw_visual_id != true_id and full_id == true_id
            raw_harmed = raw_visual_id == true_id and full_id != true_id
            if raw_visual_id != true_id:
                pair_counts[f"{true_id}->{raw_visual_id}"] += 1

            rows.append(
                {
                    "image": inst.get("image", payload.get("image", path.name)),
                    "frame_id": inst.get("frame_id", payload.get("frame_id", "")),
                    "instance_id": inst.get("instance_id", ""),
                    "true_id": true_id,
                    "raw_visual_top_id": raw_visual_id,
                    "raw_visual_score": round(raw_visual_score, 6),
                    "raw_visual_margin": round(raw_visual_margin, 6),
                    "visual_prior_top_id": visual_prior_id,
                    "visual_prior_top_posterior": round(_posterior_value(visual_prior, 0), 6),
                    "visual_prior_margin": round(visual_prior_margin, 6),
                    "visual_prior_entropy": round(visual_prior_entropy, 6),
                    "full_top_id": full_id,
                    "full_top_posterior": round(_posterior_value(full, 0), 6),
                    "full_margin": round(full_margin, 6),
                    "full_entropy": round(full_entropy, 6),
                    "margin_gain_from_morphometrics": round(full_margin - visual_prior_margin, 6),
                    "entropy_reduction_from_morphometrics": round(visual_prior_entropy - full_entropy, 6),
                    "morphometric_fields_used": full[0].get("morphometric_fields", 0) if full else 0,
                    "top1_changed_by_morphometrics": changed,
                    "corrected_by_morphometrics": corrected,
                    "harmed_by_morphometrics": harmed,
                    "raw_visual_corrected_by_full_fusion": raw_corrected,
                    "raw_visual_harmed_by_full_fusion": raw_harmed,
                    "raw_visual_correct": raw_visual_id == true_id,
                    "visual_prior_correct": visual_prior_id == true_id,
                    "full_correct": full_id == true_id,
                }
            )

    n = len(rows)
    summary = {
        "results": str(results),
        "priors": str(priors),
        "output": str(output),
        "instances": n,
        "identity_priors": len(prior_map),
        "visual_weight": visual_weight,
        "morphometric_weight": morphometric_weight,
        "prior_weight": prior_weight,
        "raw_visual_rank1_accuracy": _rate(sum(row["raw_visual_correct"] for row in rows), n),
        "visual_prior_rank1_accuracy": _rate(sum(row["visual_prior_correct"] for row in rows), n),
        "full_fusion_rank1_accuracy": _rate(sum(row["full_correct"] for row in rows), n),
        "raw_visual_margin_mean": _mean_or_none([float(row["raw_visual_margin"]) for row in rows]),
        "visual_prior_margin_mean": _mean_or_none([float(row["visual_prior_margin"]) for row in rows]),
        "full_fusion_margin_mean": _mean_or_none([float(row["full_margin"]) for row in rows]),
        "morphometric_margin_gain_mean": _mean_or_none(
            [float(row["margin_gain_from_morphometrics"]) for row in rows]
        ),
        "visual_prior_entropy_mean": _mean_or_none([float(row["visual_prior_entropy"]) for row in rows]),
        "full_fusion_entropy_mean": _mean_or_none([float(row["full_entropy"]) for row in rows]),
        "morphometric_entropy_reduction_mean": _mean_or_none(
            [float(row["entropy_reduction_from_morphometrics"]) for row in rows]
        ),
        "top1_changed_by_morphometrics": sum(row["top1_changed_by_morphometrics"] for row in rows),
        "top1_changed_by_morphometrics_rate": _rate(
            sum(row["top1_changed_by_morphometrics"] for row in rows), n
        ),
        "corrected_by_morphometrics": sum(row["corrected_by_morphometrics"] for row in rows),
        "corrected_by_morphometrics_rate": _rate(sum(row["corrected_by_morphometrics"] for row in rows), n),
        "harmed_by_morphometrics": sum(row["harmed_by_morphometrics"] for row in rows),
        "harmed_by_morphometrics_rate": _rate(sum(row["harmed_by_morphometrics"] for row in rows), n),
        "raw_visual_corrected_by_full_fusion": sum(row["raw_visual_corrected_by_full_fusion"] for row in rows),
        "raw_visual_harmed_by_full_fusion": sum(row["raw_visual_harmed_by_full_fusion"] for row in rows),
        "top_raw_visual_error_pairs": [
            {"pair": pair, "count": count} for pair, count in pair_counts.most_common(10)
        ],
        "decision_csv": str(output / "morphometric_fusion_decisions.csv"),
        "report": str(output / "morphometric_fusion_report.md"),
        "scope_note": (
            "This diagnostic isolates the effect of measurement-derived morphometric priors on identity "
            "posterior margins and entropy. It is not a substitute for a real multi-month growth study."
        ),
    }

    _write_csv(output / "morphometric_fusion_decisions.csv", rows)
    write_json(output / "morphometric_fusion_summary.json", summary)
    _write_report(output / "morphometric_fusion_report.md", summary)
    return summary


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Morphometric Fusion Effect Report",
        "",
        "This report tests whether measurement-derived identity priors change the identity posterior,",
        "rather than merely being displayed after ReID. The comparison is:",
        "",
        "- **raw visual top-1**: original ReID top-k decision;",
        "- **visual + identity-frequency prior**: Bayesian posterior with morphometric weight set to 0;",
        "- **full fusion**: Bayesian posterior with visual, identity-frequency, and morphometric terms.",
        "",
        "## Summary",
        "",
        f"- Instances: {_fmt(summary.get('instances'))}",
        f"- Identity priors: {_fmt(summary.get('identity_priors'))}",
        f"- Raw visual Rank-1 accuracy: {_fmt(summary.get('raw_visual_rank1_accuracy'))}",
        f"- Visual-prior Rank-1 accuracy: {_fmt(summary.get('visual_prior_rank1_accuracy'))}",
        f"- Full-fusion Rank-1 accuracy: {_fmt(summary.get('full_fusion_rank1_accuracy'))}",
        f"- Visual-prior posterior margin mean: {_fmt(summary.get('visual_prior_margin_mean'))}",
        f"- Full-fusion posterior margin mean: {_fmt(summary.get('full_fusion_margin_mean'))}",
        f"- Mean margin gain from morphometrics: {_fmt(summary.get('morphometric_margin_gain_mean'))}",
        f"- Visual-prior entropy mean: {_fmt(summary.get('visual_prior_entropy_mean'))}",
        f"- Full-fusion entropy mean: {_fmt(summary.get('full_fusion_entropy_mean'))}",
        f"- Mean entropy reduction from morphometrics: {_fmt(summary.get('morphometric_entropy_reduction_mean'))}",
        f"- Top-1 changes caused by morphometrics: {_fmt(summary.get('top1_changed_by_morphometrics'))}",
        f"- Corrections caused by morphometrics: {_fmt(summary.get('corrected_by_morphometrics'))}",
        f"- Harms caused by morphometrics: {_fmt(summary.get('harmed_by_morphometrics'))}",
        "",
        "## Interpretation Boundary",
        "",
        summary["scope_note"],
        "",
        "A positive margin gain or entropy reduction means body-size measurements sharpen the identity",
        "posterior under the current priors. Corrections and harms indicate whether the added",
        "morphometric evidence changes the final top-1 identity. On simple demo data the top-1",
        "identity may already be correct, so the main evidence can be uncertainty reduction rather",
        "than additional Rank-1 improvement.",
        "",
        "## Top Raw Visual Error Pairs",
        "",
    ]
    pairs = summary.get("top_raw_visual_error_pairs") or []
    if pairs:
        lines.extend(["| Pair | Count |", "|---|---:|"])
        lines.extend([f"| {row['pair']} | {row['count']} |" for row in pairs])
    else:
        lines.append("No raw visual top-1 errors were observed in this run.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/bayesian_identity_decisions/results"))
    parser.add_argument(
        "--priors", default=str(ROOT / "outputs/morphometric_identity_priors/morphometric_identity_priors.json")
    )
    parser.add_argument("--output", default=str(ROOT / "outputs/morphometric_fusion_effect_eval"))
    parser.add_argument("--visual-weight", type=float, default=8.0)
    parser.add_argument("--morphometric-weight", type=float, default=1.0)
    parser.add_argument("--prior-weight", type=float, default=0.25)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_morphometric_fusion_effect(
                results=args.results,
                priors=args.priors,
                output=args.output,
                visual_weight=args.visual_weight,
                morphometric_weight=args.morphometric_weight,
                prior_weight=args.prior_weight,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

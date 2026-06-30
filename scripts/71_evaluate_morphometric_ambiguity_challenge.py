from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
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


def _mean(values: list[float]) -> float | None:
    return round(float(mean(values)), 6) if values else None


def _rate(count: int, denom: int) -> float | None:
    return round(float(count) / denom, 6) if denom else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _make_ambiguous_topk(
    true_id: str,
    impostor_id: str,
    prior_ids: list[str],
    base_score: float,
    impostor_gap: float,
    other_score: float,
) -> list[dict[str, Any]]:
    topk = [
        {"fish_id": impostor_id, "score": round(base_score + impostor_gap, 6)},
        {"fish_id": true_id, "score": round(base_score, 6)},
    ]
    for fish_id in prior_ids:
        if fish_id not in {true_id, impostor_id}:
            topk.append({"fish_id": fish_id, "score": round(other_score, 6)})
    return topk


def evaluate_morphometric_ambiguity_challenge(
    results: str | Path,
    priors: str | Path,
    output: str | Path,
    visual_weight: float = 8.0,
    morphometric_weight: float = 1.0,
    prior_weight: float = 0.25,
    base_score: float = 0.88,
    impostor_gap: float = 0.02,
    other_score: float = 0.10,
    max_cases_per_true_impostor: int = 12,
) -> dict[str, Any]:
    results = Path(results)
    priors = Path(priors)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    prior_map = _load_priors(priors)
    prior_ids = sorted(prior_map)
    rows: list[dict[str, Any]] = []
    pair_seen: Counter[str] = Counter()

    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            true_id = _true_id(inst)
            if true_id not in prior_map:
                continue
            for impostor_id in prior_ids:
                if impostor_id == true_id:
                    continue
                pair_key = f"{true_id}->{impostor_id}"
                if pair_seen[pair_key] >= max_cases_per_true_impostor:
                    continue
                pair_seen[pair_key] += 1
                challenge = dict(inst)
                challenge["topk"] = _make_ambiguous_topk(
                    true_id=true_id,
                    impostor_id=impostor_id,
                    prior_ids=prior_ids,
                    base_score=base_score,
                    impostor_gap=impostor_gap,
                    other_score=other_score,
                )

                visual_prior = posterior_for_instance(
                    challenge,
                    prior_map,
                    visual_weight=visual_weight,
                    morphometric_weight=0.0,
                    prior_weight=prior_weight,
                )
                full = posterior_for_instance(
                    challenge,
                    prior_map,
                    visual_weight=visual_weight,
                    morphometric_weight=morphometric_weight,
                    prior_weight=prior_weight,
                )
                visual_id = _posterior_top_id(visual_prior)
                full_id = _posterior_top_id(full)
                visual_correct = visual_id == true_id
                full_correct = full_id == true_id
                rows.append(
                    {
                        "image": inst.get("image", payload.get("image", path.name)),
                        "frame_id": inst.get("frame_id", payload.get("frame_id", "")),
                        "instance_id": inst.get("instance_id", ""),
                        "true_id": true_id,
                        "impostor_id": impostor_id,
                        "challenge_pair": pair_key,
                        "raw_ambiguous_visual_top_id": impostor_id,
                        "visual_prior_top_id": visual_id,
                        "visual_prior_top_posterior": round(_posterior_value(visual_prior, 0), 6),
                        "visual_prior_margin": round(_posterior_margin(visual_prior), 6),
                        "full_top_id": full_id,
                        "full_top_posterior": round(_posterior_value(full, 0), 6),
                        "full_margin": round(_posterior_margin(full), 6),
                        "margin_gain_from_morphometrics": round(
                            _posterior_margin(full) - _posterior_margin(visual_prior), 6
                        ),
                        "morphometric_fields_used": full[0].get("morphometric_fields", 0) if full else 0,
                        "visual_prior_correct": visual_correct,
                        "full_correct": full_correct,
                        "recovered_by_morphometrics": (not visual_correct) and full_correct,
                        "harmed_by_morphometrics": visual_correct and not full_correct,
                    }
                )

    n = len(rows)
    by_pair: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["challenge_pair"])].append(row)
    for pair, pair_rows in sorted(grouped.items()):
        denom = len(pair_rows)
        by_pair[pair] = {
            "cases": denom,
            "visual_prior_accuracy": _rate(sum(row["visual_prior_correct"] for row in pair_rows), denom),
            "full_fusion_accuracy": _rate(sum(row["full_correct"] for row in pair_rows), denom),
            "recovered": sum(row["recovered_by_morphometrics"] for row in pair_rows),
            "harmed": sum(row["harmed_by_morphometrics"] for row in pair_rows),
            "mean_margin_gain": _mean([float(row["margin_gain_from_morphometrics"]) for row in pair_rows]),
        }

    summary = {
        "results": str(results),
        "priors": str(priors),
        "output": str(output),
        "challenge_type": "synthetic_near_tie_wrong_top1",
        "scope_note": (
            "This is a controlled stress test, not real deployment accuracy. It asks whether "
            "morphometric priors can recover the true identity when visual evidence is nearly tied "
            "but the top-1 visual candidate is deliberately set to an impostor."
        ),
        "instances": n,
        "identity_priors": len(prior_map),
        "base_score_true_id": base_score,
        "impostor_gap": impostor_gap,
        "impostor_score": round(base_score + impostor_gap, 6),
        "visual_weight": visual_weight,
        "morphometric_weight": morphometric_weight,
        "prior_weight": prior_weight,
        "ambiguous_visual_top1_accuracy": 0.0 if n else None,
        "visual_prior_accuracy": _rate(sum(row["visual_prior_correct"] for row in rows), n),
        "full_fusion_accuracy": _rate(sum(row["full_correct"] for row in rows), n),
        "recovered_by_morphometrics": sum(row["recovered_by_morphometrics"] for row in rows),
        "recovered_by_morphometrics_rate": _rate(sum(row["recovered_by_morphometrics"] for row in rows), n),
        "harmed_by_morphometrics": sum(row["harmed_by_morphometrics"] for row in rows),
        "harmed_by_morphometrics_rate": _rate(sum(row["harmed_by_morphometrics"] for row in rows), n),
        "mean_margin_gain_from_morphometrics": _mean(
            [float(row["margin_gain_from_morphometrics"]) for row in rows]
        ),
        "by_pair": by_pair,
        "decision_csv": str(output / "morphometric_ambiguity_challenge_decisions.csv"),
        "report": str(output / "morphometric_ambiguity_challenge_report.md"),
    }
    _write_csv(output / "morphometric_ambiguity_challenge_decisions.csv", rows)
    write_json(output / "morphometric_ambiguity_challenge_summary.json", summary)
    _write_report(output / "morphometric_ambiguity_challenge_report.md", summary)
    return summary


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Morphometric Ambiguity Challenge Report",
        "",
        summary["scope_note"],
        "",
        "## Setup",
        "",
        f"- Challenge type: `{summary['challenge_type']}`",
        f"- Cases: {_fmt(summary.get('instances'))}",
        f"- True-ID visual score: {_fmt(summary.get('base_score_true_id'))}",
        f"- Impostor visual score: {_fmt(summary.get('impostor_score'))}",
        "",
        "## Aggregate Results",
        "",
        f"- Ambiguous visual top-1 accuracy: {_fmt(summary.get('ambiguous_visual_top1_accuracy'))}",
        f"- Visual-prior posterior accuracy: {_fmt(summary.get('visual_prior_accuracy'))}",
        f"- Full visual+morphometric posterior accuracy: {_fmt(summary.get('full_fusion_accuracy'))}",
        f"- Recovered by morphometrics: {_fmt(summary.get('recovered_by_morphometrics'))}",
        f"- Harmed by morphometrics: {_fmt(summary.get('harmed_by_morphometrics'))}",
        f"- Mean margin gain from morphometrics: {_fmt(summary.get('mean_margin_gain_from_morphometrics'))}",
        "",
        "## Pair-Level Results",
        "",
        "| Pair | Cases | Visual-prior acc. | Full acc. | Recovered | Harmed | Mean margin gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair, row in (summary.get("by_pair") or {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    pair,
                    _fmt(row.get("cases")),
                    _fmt(row.get("visual_prior_accuracy")),
                    _fmt(row.get("full_fusion_accuracy")),
                    _fmt(row.get("recovered")),
                    _fmt(row.get("harmed")),
                    _fmt(row.get("mean_margin_gain")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/bayesian_identity_decisions/results"))
    parser.add_argument(
        "--priors", default=str(ROOT / "outputs/morphometric_identity_priors/morphometric_identity_priors.json")
    )
    parser.add_argument("--output", default=str(ROOT / "outputs/morphometric_ambiguity_challenge_eval"))
    parser.add_argument("--visual-weight", type=float, default=8.0)
    parser.add_argument("--morphometric-weight", type=float, default=1.0)
    parser.add_argument("--prior-weight", type=float, default=0.25)
    parser.add_argument("--base-score", type=float, default=0.88)
    parser.add_argument("--impostor-gap", type=float, default=0.02)
    parser.add_argument("--other-score", type=float, default=0.10)
    parser.add_argument("--max-cases-per-true-impostor", type=int, default=12)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_morphometric_ambiguity_challenge(
                results=args.results,
                priors=args.priors,
                output=args.output,
                visual_weight=args.visual_weight,
                morphometric_weight=args.morphometric_weight,
                prior_weight=args.prior_weight,
                base_score=args.base_score,
                impostor_gap=args.impostor_gap,
                other_score=args.other_score,
                max_cases_per_true_impostor=args.max_cases_per_true_impostor,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

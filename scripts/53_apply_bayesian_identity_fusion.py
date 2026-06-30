from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.bayesian_identity import IdentityPrior, decide_bayesian_action, posterior_for_instance
from fish_industrial.utils import read_json, write_json


def _load_priors(path: Path) -> dict[str, IdentityPrior]:
    payload = read_json(path)
    priors = {}
    for fish_id, raw in payload.get("priors", {}).items():
        priors[fish_id] = IdentityPrior(
            fish_id=fish_id,
            observations=int(raw.get("observations") or 1),
            traits=raw.get("traits") or {},
        )
    return priors


def _gallery_threshold(bundle: Path | None) -> float:
    if bundle is None:
        return 0.0
    gallery = read_json(bundle / "reid_gallery.json")
    return float(gallery.get("threshold", 0.0))


def apply_bayesian_fusion(
    results: str | Path,
    priors: str | Path,
    output: str | Path,
    bundle: str | Path | None = None,
    visual_weight: float = 8.0,
    morphometric_weight: float = 1.0,
    prior_weight: float = 0.25,
    auto_accept_posterior: float = 0.90,
    min_margin: float = 0.15,
) -> dict:
    results = Path(results)
    priors_path = Path(priors)
    output = Path(output)
    output_results = output / "results"
    if output.exists():
        shutil.rmtree(output)
    output_results.mkdir(parents=True, exist_ok=True)
    priors_map = _load_priors(priors_path)
    unknown_threshold = _gallery_threshold(Path(bundle)) if bundle else 0.0
    rows = []
    action_counts = Counter()

    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        new_instances = []
        for inst in payload.get("instances", []):
            posterior = posterior_for_instance(
                inst,
                priors_map,
                visual_weight=visual_weight,
                morphometric_weight=morphometric_weight,
                prior_weight=prior_weight,
            )
            decision = decide_bayesian_action(
                posterior,
                inst.get("topk") or [],
                unknown_score_threshold=unknown_threshold,
                auto_accept_posterior=auto_accept_posterior,
                min_margin=min_margin,
            )
            enriched = dict(inst)
            enriched["bayesian_posterior"] = posterior
            enriched["bayesian_top_id"] = posterior[0]["fish_id"] if posterior else "UNKNOWN"
            enriched["bayesian_top_posterior"] = posterior[0]["posterior"] if posterior else 0.0
            enriched["bayesian_action"] = decision["action"]
            enriched["bayesian_display_id"] = decision["display_id"]
            enriched["bayesian_reason"] = decision["reason"]
            enriched["bayesian_review_required"] = decision["review_required"]
            new_instances.append(enriched)
            action_counts[decision["action"]] += 1
            rows.append(
                {
                    "image": enriched.get("image", payload.get("image", "")),
                    "frame_id": enriched.get("frame_id", payload.get("frame_id", "")),
                    "instance_id": enriched.get("instance_id", ""),
                    "predicted_id": enriched.get("predicted_id", ""),
                    "bayesian_top_id": enriched["bayesian_top_id"],
                    "bayesian_top_posterior": enriched["bayesian_top_posterior"],
                    "bayesian_action": decision["action"],
                    "bayesian_display_id": decision["display_id"],
                    "bayesian_reason": decision["reason"],
                    "bayesian_review_required": decision["review_required"],
                    "posterior_json": json.dumps(posterior[:5], ensure_ascii=False),
                }
            )
        payload["instances"] = new_instances
        write_json(output_results / path.name, payload)

    csv_path = output / "bayesian_identity_decisions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "results": str(results),
        "priors": str(priors_path),
        "output": str(output),
        "instances": len(rows),
        "identity_priors": len(priors_map),
        "visual_weight": visual_weight,
        "morphometric_weight": morphometric_weight,
        "prior_weight": prior_weight,
        "auto_accept_posterior": auto_accept_posterior,
        "min_margin": min_margin,
        "unknown_threshold": unknown_threshold,
        "action_counts": dict(action_counts),
        "review_required": sum(1 for row in rows if str(row["bayesian_review_required"]).lower() == "true"),
        "decision_csv": str(csv_path),
    }
    write_json(output / "bayesian_identity_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/deploy_inference_after_continual/results"))
    parser.add_argument("--priors", default=str(ROOT / "outputs/morphometric_identity_priors/morphometric_identity_priors.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/bayesian_identity_decisions"))
    parser.add_argument("--bundle", default=str(ROOT / "deploy_bundle"))
    parser.add_argument("--visual-weight", type=float, default=8.0)
    parser.add_argument("--morphometric-weight", type=float, default=1.0)
    parser.add_argument("--prior-weight", type=float, default=0.25)
    parser.add_argument("--auto-accept-posterior", type=float, default=0.90)
    parser.add_argument("--min-margin", type=float, default=0.15)
    args = parser.parse_args()
    print(
        json.dumps(
            apply_bayesian_fusion(
                results=args.results,
                priors=args.priors,
                output=args.output,
                bundle=args.bundle,
                visual_weight=args.visual_weight,
                morphometric_weight=args.morphometric_weight,
                prior_weight=args.prior_weight,
                auto_accept_posterior=args.auto_accept_posterior,
                min_margin=args.min_margin,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

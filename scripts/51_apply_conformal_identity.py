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

from fish_industrial.risk_control import decide_identity_action, prediction_set
from fish_industrial.utils import read_json, write_json


def _gallery_threshold(bundle: Path) -> float:
    gallery = read_json(bundle / "reid_gallery.json")
    return float(gallery.get("threshold", 0.0))


def apply_conformal(
    results: str | Path,
    calibration: str | Path,
    output: str | Path,
    bundle: str | Path | None = None,
) -> dict[str, Any]:
    results = Path(results)
    calibration = Path(calibration)
    output = Path(output)
    output_results = output / "results"
    if output.exists():
        shutil.rmtree(output)
    output_results.mkdir(parents=True, exist_ok=True)

    cal = read_json(calibration)
    score_threshold = float(cal["calibration"]["score_threshold"])
    unknown_threshold = _gallery_threshold(Path(bundle)) if bundle else score_threshold
    rows: list[dict[str, Any]] = []
    action_counts = Counter()
    set_size_counts = Counter()

    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        new_instances = []
        for inst in payload.get("instances", []):
            topk = inst.get("topk") or []
            pred_set = prediction_set(topk, score_threshold)
            decision = decide_identity_action(topk, pred_set, unknown_score_threshold=unknown_threshold)
            enriched = dict(inst)
            enriched["conformal_prediction_set"] = pred_set
            enriched["conformal_set_size"] = len(pred_set)
            enriched["risk_control_action"] = decision["action"]
            enriched["risk_control_display_id"] = decision["display_id"]
            enriched["risk_control_reason"] = decision["reason"]
            enriched["review_required"] = decision["review_required"]
            new_instances.append(enriched)
            action_counts[decision["action"]] += 1
            set_size_counts[str(len(pred_set))] += 1
            rows.append(
                {
                    "image": enriched.get("image", payload.get("image", "")),
                    "frame_id": enriched.get("frame_id", payload.get("frame_id", "")),
                    "instance_id": enriched.get("instance_id", ""),
                    "predicted_id": enriched.get("predicted_id", ""),
                    "score": enriched.get("score", ""),
                    "set_size": len(pred_set),
                    "prediction_set": json.dumps(pred_set, ensure_ascii=False),
                    "action": decision["action"],
                    "display_id": decision["display_id"],
                    "reason": decision["reason"],
                    "review_required": decision["review_required"],
                }
            )
        payload["instances"] = new_instances
        write_json(output_results / path.name, payload)

    csv_path = output / "conformal_identity_decisions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "frame_id",
                "instance_id",
                "predicted_id",
                "score",
                "set_size",
                "prediction_set",
                "action",
                "display_id",
                "reason",
                "review_required",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "results": str(results),
        "calibration": str(calibration),
        "output": str(output),
        "score_threshold": score_threshold,
        "unknown_threshold": unknown_threshold,
        "instances": len(rows),
        "action_counts": dict(action_counts),
        "set_size_counts": dict(set_size_counts),
        "review_required": sum(1 for row in rows if str(row["review_required"]).lower() == "true"),
        "decision_csv": str(csv_path),
    }
    write_json(output / "conformal_identity_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/deploy_inference_after_continual/results"))
    parser.add_argument("--calibration", default=str(ROOT / "outputs/conformal_identity_calibration/conformal_identity_calibration.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/conformal_identity_decisions"))
    parser.add_argument("--bundle", default=str(ROOT / "deploy_bundle"))
    args = parser.parse_args()
    print(json.dumps(apply_conformal(args.results, args.calibration, args.output, args.bundle), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

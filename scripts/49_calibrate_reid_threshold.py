from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.gallery import extract_feature
from fish_industrial.utils import list_images, read_json, write_json


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype="float32")
    return float(np.percentile(arr, q))


def _load_gallery(gallery_path: Path) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    payload = read_json(gallery_path)
    fish_ids = list(payload["fish_ids"])
    features = np.asarray(payload["features"], dtype="float32")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-6)
    return fish_ids, features, payload


def _score_reference_crops(reference_root: Path, fish_ids: list[str], features: np.ndarray) -> tuple[list[dict], list[float], list[float]]:
    rows: list[dict] = []
    same_scores: list[float] = []
    different_scores: list[float] = []
    id_to_index = {fish_id: idx for idx, fish_id in enumerate(fish_ids)}
    for fish_id in fish_ids:
        fish_dir = reference_root / fish_id
        if not fish_dir.is_dir():
            continue
        for image_path in list_images(fish_dir):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            feat = extract_feature(image)
            scores = features @ feat
            own_idx = id_to_index[fish_id]
            own_score = float(scores[own_idx])
            impostor_scores = [float(scores[i]) for i in range(len(fish_ids)) if i != own_idx]
            same_scores.append(own_score)
            different_scores.extend(impostor_scores)
            rows.append(
                {
                    "crop": str(image_path),
                    "fish_id": fish_id,
                    "same_score": round(own_score, 6),
                    "max_impostor_score": round(max(impostor_scores) if impostor_scores else 0.0, 6),
                }
            )
    return rows, same_scores, different_scores


def calibrate_threshold(
    gallery: str | Path,
    reference_root: str | Path,
    output: str | Path,
    target_false_accept_rate: float = 0.01,
    min_true_accept_rate: float = 0.95,
    apply_to_gallery: bool = False,
) -> dict[str, Any]:
    gallery_path = Path(gallery)
    reference_root = Path(reference_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    fish_ids, features, payload = _load_gallery(gallery_path)
    rows, same_scores, different_scores = _score_reference_crops(reference_root, fish_ids, features)
    if not same_scores:
        raise RuntimeError(f"No reference crops could be scored under {reference_root}")

    if different_scores:
        # Integer-constrained FAR: with N impostor scores and threshold using
        # `score >= threshold`, allow at most floor(target_far * N) accepted
        # impostors. This is stricter and more interpretable than a percentile
        # when N is small.
        impostor_desc = sorted(different_scores, reverse=True)
        allowed_false_accepts = int(math.floor(target_false_accept_rate * len(impostor_desc)))
        if allowed_false_accepts >= len(impostor_desc):
            threshold_far = 0.0
        else:
            threshold_far = float(np.nextafter(impostor_desc[allowed_false_accepts], 1.0))
    else:
        threshold_far = 0.0
    threshold_tar = _percentile(same_scores, 100.0 * (1.0 - min_true_accept_rate))
    # Prefer the lowest threshold that satisfies the target false-accept rate.
    # If this is below the same-score lower quantile, the target true-accept
    # rate is also expected to hold. If not, the cohort is intrinsically
    # overlapping and the report should be reviewed before applying.
    calibrated = float(np.nextafter(threshold_far, 1.0)) if different_scores else threshold_far
    calibrated = float(np.clip(calibrated, 0.0, 0.9999))

    accepted_same = sum(score >= calibrated for score in same_scores)
    accepted_diff = sum(score >= calibrated for score in different_scores)
    observed_false_accept_rate = accepted_diff / len(different_scores) if different_scores else 0.0
    observed_true_accept_rate = accepted_same / len(same_scores)
    calibration_status = (
        "pass"
        if observed_false_accept_rate <= target_false_accept_rate and observed_true_accept_rate >= min_true_accept_rate
        else "review"
    )
    report = {
        "gallery": str(gallery_path),
        "reference_root": str(reference_root),
        "fish_ids": fish_ids,
        "samples": len(same_scores),
        "impostor_pairs": len(different_scores),
        "old_threshold": float(payload.get("threshold", 0.0)),
        "calibrated_threshold": round(calibrated, 6),
        "same_score_min_true_accept_threshold": round(threshold_tar, 6),
        "impostor_target_false_accept_threshold": round(threshold_far, 6),
        "allowed_false_accepts": int(math.floor(target_false_accept_rate * len(different_scores))) if different_scores else 0,
        "target_false_accept_rate": target_false_accept_rate,
        "observed_false_accept_rate": round(observed_false_accept_rate, 6),
        "target_min_true_accept_rate": min_true_accept_rate,
        "observed_true_accept_rate": round(observed_true_accept_rate, 6),
        "calibration_status": calibration_status,
        "same_score_summary": {
            "min": round(min(same_scores), 6),
            "median": round(statistics.median(same_scores), 6),
            "mean": round(statistics.mean(same_scores), 6),
            "max": round(max(same_scores), 6),
        },
        "different_score_summary": {
            "min": round(min(different_scores), 6) if different_scores else None,
            "median": round(statistics.median(different_scores), 6) if different_scores else None,
            "mean": round(statistics.mean(different_scores), 6) if different_scores else None,
            "max": round(max(different_scores), 6) if different_scores else None,
        },
        "apply_to_gallery": apply_to_gallery,
    }

    write_json(output / "reid_threshold_calibration_report.json", report)
    with (output / "reid_threshold_scores.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if apply_to_gallery:
        payload["threshold"] = calibrated
        payload.setdefault("threshold_calibration", {})
        payload["threshold_calibration"] = {
            "method": "reference_crop_same_vs_impostor_scores",
            "target_false_accept_rate": target_false_accept_rate,
            "min_true_accept_rate": min_true_accept_rate,
            "report": str(output / "reid_threshold_calibration_report.json"),
        }
        write_json(gallery_path, payload)

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", default=str(ROOT / "deploy_bundle/reid_gallery.json"))
    parser.add_argument("--reference-root", default=str(ROOT / "data/demo_dataset/reference_crops"))
    parser.add_argument("--output", default=str(ROOT / "outputs/reid_threshold_calibration"))
    parser.add_argument("--target-false-accept-rate", type=float, default=0.01)
    parser.add_argument("--min-true-accept-rate", type=float, default=0.95)
    parser.add_argument("--apply-to-gallery", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            calibrate_threshold(
                gallery=args.gallery,
                reference_root=args.reference_root,
                output=args.output,
                target_false_accept_rate=args.target_false_accept_rate,
                min_true_accept_rate=args.min_true_accept_rate,
                apply_to_gallery=args.apply_to_gallery,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.geometry import FISH_TRAIT_FIELDS
from fish_industrial.utils import write_json


def _read_observations(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(statistics.median(values)), 4)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 4)


def _stdev(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return round(float(statistics.stdev(values)), 4)


def _frame_span(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frames = []
    for row in rows:
        value = _float(row, "frame_id")
        if value is not None:
            frames.append(int(value))
    if not frames:
        return {"first_frame": None, "last_frame": None, "frame_span": None}
    return {
        "first_frame": min(frames),
        "last_frame": max(frames),
        "frame_span": max(frames) - min(frames),
    }


def _profile_for_identity(identity: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [_float(row, "reid_score") for row in rows]
    scores = [v for v in scores if v is not None]
    quality = [_float(row, "measurement_quality") for row in rows]
    quality = [v for v in quality if v is not None]
    cameras = sorted({str(row.get("camera_id", "")) for row in rows if row.get("camera_id")})
    crops = [row.get("crop", "") for row in rows if row.get("crop")]

    profile: dict[str, Any] = {
        "reid_id": identity,
        "observations": len(rows),
        "cameras": cameras,
        "avg_reid_score": _mean(scores),
        "min_reid_score": round(min(scores), 4) if scores else None,
        "avg_measurement_quality": _mean(quality),
        "full_geometry_observations": sum(str(row.get("has_full_geometry", "")).lower() == "true" for row in rows),
        "example_crops": crops[:8],
    }
    profile.update(_frame_span(rows))

    for field in FISH_TRAIT_FIELDS:
        values = [_float(row, field) for row in rows]
        values = [v for v in values if v is not None]
        profile[f"{field}_mean"] = _mean(values)
        profile[f"{field}_median"] = _median(values)
        profile[f"{field}_std"] = _stdev(values)
    return profile


def _review_row(row: dict[str, Any], reason: str) -> dict[str, Any]:
    keys = [
        "observation_id",
        "image",
        "frame_id",
        "camera_id",
        "instance_id",
        "reid_id",
        "reid_score",
        "reid_status",
        "source_fish_id",
        "crop",
        "total_length_cm",
        "body_height_cm",
        "measurement_quality",
        "topk_json",
    ]
    out = {key: row.get(key, "") for key in keys}
    out["review_reason"] = reason
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_identity_profiles(
    observations: str | Path,
    output: str | Path,
    low_score_threshold: float = 0.88,
    min_quality_for_continual: float = 1.0,
    max_samples_per_identity: int = 20,
) -> dict[str, Any]:
    rows = _read_observations(observations)
    output = Path(output)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        identity = str(row.get("reid_id", "")).strip() or "UNKNOWN"
        grouped[identity].append(row)

    profiles = [
        _profile_for_identity(identity, identity_rows)
        for identity, identity_rows in sorted(grouped.items())
        if identity.upper() != "UNKNOWN"
    ]

    unknown_queue = [
        _review_row(row, "unknown_identity")
        for row in rows
        if str(row.get("reid_status", "")).lower() == "unknown" or str(row.get("reid_id", "")).upper() == "UNKNOWN"
    ]
    low_confidence_queue = [
        _review_row(row, "low_reid_score")
        for row in rows
        if str(row.get("reid_id", "")).upper() != "UNKNOWN"
        and (_float(row, "reid_score") is not None and _float(row, "reid_score") < low_score_threshold)
    ]

    continual_rows: list[dict[str, Any]] = []
    for identity, identity_rows in sorted(grouped.items()):
        if identity.upper() == "UNKNOWN":
            continue
        candidates = [
            row
            for row in identity_rows
            if (_float(row, "measurement_quality") or 0.0) >= min_quality_for_continual
            and (_float(row, "reid_score") or 0.0) >= low_score_threshold
            and row.get("crop")
        ]
        candidates = sorted(candidates, key=lambda row: float(row.get("reid_score") or 0.0), reverse=True)
        for row in candidates[:max_samples_per_identity]:
            continual_rows.append(_review_row(row, "high_quality_old_identity_sample"))

    output.mkdir(parents=True, exist_ok=True)
    profiles_path = output / "identity_profiles.json"
    unknown_path = output / "unknown_enrollment_queue.csv"
    review_path = output / "manual_review_queue.csv"
    continual_path = output / "continual_learning_candidates.csv"
    summary_path = output / "identity_profile_summary.json"

    write_json(profiles_path, {"profiles": profiles})
    _write_csv(unknown_path, unknown_queue)
    _write_csv(review_path, low_confidence_queue)
    _write_csv(continual_path, continual_rows)

    summary = {
        "observations": len(rows),
        "known_identities": len(profiles),
        "unknown_candidates": len(unknown_queue),
        "low_confidence_candidates": len(low_confidence_queue),
        "continual_learning_candidates": len(continual_rows),
        "low_score_threshold": low_score_threshold,
        "min_quality_for_continual": min_quality_for_continual,
        "outputs": {
            "identity_profiles": str(profiles_path),
            "unknown_enrollment_queue": str(unknown_path),
            "manual_review_queue": str(review_path),
            "continual_learning_candidates": str(continual_path),
        },
    }
    write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build identity profiles and review queues from the joint measurement-ReID observation table."
    )
    parser.add_argument(
        "--observations",
        default=str(ROOT / "outputs/identity_observations/identity_measurement_observations.csv"),
    )
    parser.add_argument("--output", default=str(ROOT / "outputs/identity_profiles"))
    parser.add_argument("--low-score-threshold", type=float, default=0.88)
    parser.add_argument("--min-quality-for-continual", type=float, default=1.0)
    parser.add_argument("--max-samples-per-identity", type=int, default=20)
    args = parser.parse_args()
    summary = build_identity_profiles(
        observations=args.observations,
        output=args.output,
        low_score_threshold=args.low_score_threshold,
        min_quality_for_continual=args.min_quality_for_continual,
        max_samples_per_identity=args.max_samples_per_identity,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.geometry import FISH_TRAIT_FIELDS
from fish_industrial.utils import read_json, write_json


BASE_FIELDS = [
    "observation_id",
    "image",
    "source_image",
    "result_file",
    "frame_id",
    "camera_id",
    "instance_id",
    "tracklet_id",
    "reid_id",
    "reid_score",
    "reid_status",
    "source_fish_id",
    "label",
    "detector_confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "crop",
    "measurement_quality",
    "has_full_geometry",
    "topk_json",
]


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_value(inst: dict[str, Any], geometry: dict[str, Any], field: str) -> float | None:
    if field in geometry:
        return _as_float(geometry[field])
    legacy = {
        "total_length_cm": ["length_cm", "total_length"],
        "body_height_cm": ["width_cm", "body_height"],
        "width_cm": ["width_cm"],
        "body_length_cm": ["body_length"],
        "caudal_peduncle_length_cm": ["caudal_peduncle_length"],
        "caudal_peduncle_height_cm": ["caudal_peduncle_height"],
        "eye_diameter_cm": ["eye_diameter"],
    }
    for name in legacy.get(field, []):
        if name in inst:
            return _as_float(inst[name])
    return None


def _observation_id(payload: dict[str, Any], inst: dict[str, Any], result_file: Path) -> str:
    camera_id = str(inst.get("camera_id", payload.get("camera_id", "cam")))
    frame_id = inst.get("frame_id", payload.get("frame_id", result_file.stem))
    instance_id = inst.get("instance_id", 0)
    try:
        frame_part = f"{int(frame_id):06d}"
    except (TypeError, ValueError):
        frame_part = str(frame_id)
    try:
        instance_part = f"{int(instance_id):02d}"
    except (TypeError, ValueError):
        instance_part = str(instance_id)
    return f"{camera_id}_f{frame_part}_i{instance_part}"


def _flatten_instance(payload: dict[str, Any], inst: dict[str, Any], result_file: Path) -> dict[str, Any]:
    image = inst.get("image", payload.get("image", ""))
    source_image = str(inst.get("source_image", image))
    predicted_id = inst.get("predicted_id") or inst.get("reid_id") or inst.get("display_id") or ""
    bbox = list(inst.get("bbox_xyxy") or [None, None, None, None])
    bbox = (bbox + [None, None, None, None])[:4]
    geometry = dict(inst.get("geometry") or inst.get("metrics") or {})

    row: dict[str, Any] = {
        "observation_id": _observation_id(payload, inst, result_file),
        "image": image,
        "source_image": source_image,
        "result_file": str(result_file),
        "frame_id": inst.get("frame_id", payload.get("frame_id")),
        "camera_id": inst.get("camera_id", payload.get("camera_id")),
        "instance_id": inst.get("instance_id"),
        "tracklet_id": inst.get("tracklet_id", ""),
        "reid_id": predicted_id,
        "reid_score": inst.get("score", inst.get("reid_score", "")),
        "reid_status": "unknown" if str(predicted_id).upper() == "UNKNOWN" else "known",
        "source_fish_id": inst.get("source_fish_id", inst.get("fish_id", "")),
        "label": inst.get("label", inst.get("category", "")),
        "detector_confidence": inst.get("confidence", inst.get("detector_confidence", "")),
        "bbox_x1": bbox[0],
        "bbox_y1": bbox[1],
        "bbox_x2": bbox[2],
        "bbox_y2": bbox[3],
        "crop": inst.get("crop", ""),
        "topk_json": json.dumps(inst.get("topk", []), ensure_ascii=False),
    }

    present = 0
    for field in FISH_TRAIT_FIELDS:
        value_cm = _metric_value(inst, geometry, field)
        row[field] = "" if value_cm is None else round(value_cm, 4)
        row[field.replace("_cm", "_mm")] = "" if value_cm is None else round(value_cm * 10.0, 4)
        if value_cm is not None:
            present += 1

    row["measurement_quality"] = round(present / max(1, len(FISH_TRAIT_FIELDS)), 4)
    row["has_full_geometry"] = present == len(FISH_TRAIT_FIELDS)
    return row


def iter_result_rows(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result_file in sorted(results_dir.glob("*.json")):
        payload = read_json(result_file)
        for inst in payload.get("instances", []):
            rows.append(_flatten_instance(payload, inst, result_file))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    metric_fields: list[str] = []
    for field in FISH_TRAIT_FIELDS:
        metric_fields.extend([field, field.replace("_cm", "_mm")])
    fieldnames = BASE_FIELDS + metric_fields
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: list[dict[str, Any]], results_dir: Path, csv_path: Path, jsonl_path: Path) -> dict[str, Any]:
    identity_counts: dict[str, int] = {}
    camera_counts: dict[str, int] = {}
    full_geometry = 0
    unknown = 0
    for row in rows:
        identity = str(row.get("reid_id", ""))
        identity_counts[identity] = identity_counts.get(identity, 0) + 1
        camera = str(row.get("camera_id", ""))
        camera_counts[camera] = camera_counts.get(camera, 0) + 1
        full_geometry += int(bool(row.get("has_full_geometry")))
        unknown += int(row.get("reid_status") == "unknown")
    return {
        "results_dir": str(results_dir),
        "csv": str(csv_path),
        "jsonl": str(jsonl_path),
        "observations": len(rows),
        "known_observations": len(rows) - unknown,
        "unknown_observations": unknown,
        "identities": len([k for k in identity_counts if k and k.upper() != "UNKNOWN"]),
        "full_geometry_observations": full_geometry,
        "camera_counts": dict(sorted(camera_counts.items())),
        "top_identities": [
            {"reid_id": k, "observations": v}
            for k, v in sorted(identity_counts.items(), key=lambda item: item[1], reverse=True)[:20]
        ],
        "trait_fields": FISH_TRAIT_FIELDS,
    }


def export_identity_observations(results: str | Path, output_dir: str | Path) -> dict[str, Any]:
    results_dir = Path(results)
    output_dir = Path(output_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")
    rows = iter_result_rows(results_dir)
    csv_path = output_dir / "identity_measurement_observations.csv"
    jsonl_path = output_dir / "identity_measurement_observations.jsonl"
    summary_path = output_dir / "identity_measurement_observations_summary.json"
    write_csv(csv_path, rows)
    write_jsonl(jsonl_path, rows)
    summary = summarize(rows, results_dir, csv_path, jsonl_path)
    write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export joint ReID + measurement observations for enrollment, analytics, and continual learning."
    )
    parser.add_argument("--results", default=str(ROOT / "outputs/deploy_inference/results"))
    parser.add_argument("--output", default=str(ROOT / "outputs/identity_observations"))
    args = parser.parse_args()
    summary = export_identity_observations(args.results, args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

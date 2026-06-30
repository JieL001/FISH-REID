from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.geometry import FISH_TRAIT_FIELDS
from fish_industrial.utils import read_json, write_json


def _as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _trait(inst: dict, field: str) -> float | None:
    geometry = inst.get("geometry") or {}
    if field in geometry:
        return _as_float(geometry[field])
    legacy = {
        "total_length_cm": ["length_cm", "total_length"],
        "body_height_cm": ["width_cm", "body_height"],
        "width_cm": ["width_cm"],
    }
    for name in legacy.get(field, []):
        if name in inst:
            return _as_float(inst[name])
    return None


def _bbox_area(inst: dict) -> float | None:
    bbox = inst.get("bbox_xyxy")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x2 - x1) * (y2 - y1)


def _flatten(results_dir: Path) -> tuple[list[dict], list[dict]]:
    frames: list[dict] = []
    rows: list[dict] = []
    for result_file in sorted(results_dir.glob("*.json")):
        payload = read_json(result_file)
        instances = payload.get("instances", [])
        frames.append({"file": result_file.name, "image": payload.get("image", result_file.stem), "instances": len(instances)})
        for inst in instances:
            row = dict(inst)
            row["_result_file"] = str(result_file)
            row["_image"] = inst.get("image", payload.get("image", result_file.stem))
            row["_frame_id"] = inst.get("frame_id", payload.get("frame_id", result_file.stem))
            row["_camera_id"] = inst.get("camera_id", payload.get("camera_id", ""))
            row["_predicted_id"] = str(inst.get("predicted_id") or inst.get("reid_id") or "")
            row["_score"] = _as_float(inst.get("score", inst.get("reid_score"))) or 0.0
            row["_bbox_area"] = _bbox_area(inst)
            rows.append(row)
    return frames, rows


def _write_issue_csv(path: Path, issues: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["severity", "type", "image", "frame_id", "instance_id", "reid_id", "score", "detail"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(issues)


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# Production Inference Audit",
        "",
        f"- Results: `{report['results_dir']}`",
        f"- Frames: {report['frames']}",
        f"- Instances: {report['instances']}",
        f"- Known observations: {report['known_observations']}",
        f"- Unknown observations: {report['unknown_observations']}",
        f"- Low-confidence observations: {report['low_confidence_observations']}",
        f"- Same-frame duplicate-ID issues: {report['duplicate_id_issues']}",
        f"- Measurement outlier issues: {report['measurement_outlier_issues']}",
        f"- Missing-geometry issues: {report['missing_geometry_issues']}",
        f"- Overall status: **{report['status']}**",
        "",
        "## Identity Counts",
        "",
    ]
    for item in report["identity_counts"][:30]:
        lines.append(f"- `{item['reid_id']}`: {item['count']}")
    lines.extend(["", "## Top Issues", ""])
    for issue in report["top_issues"][:30]:
        lines.append(
            f"- **{issue['severity']} / {issue['type']}** "
            f"{issue.get('image', '')} frame={issue.get('frame_id', '')} "
            f"id={issue.get('reid_id', '')}: {issue.get('detail', '')}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_results(
    results: str | Path,
    output: str | Path,
    low_score_threshold: float = 0.88,
    max_length_cv: float = 0.12,
    max_width_cv: float = 0.15,
) -> dict:
    results_dir = Path(results)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames, rows = _flatten(results_dir)

    issues: list[dict] = []
    identity_counts = Counter(row["_predicted_id"] for row in rows)
    unknown_rows = [row for row in rows if row["_predicted_id"].upper() == "UNKNOWN"]
    low_score_rows = [row for row in rows if row["_score"] < low_score_threshold]

    for row in low_score_rows:
        issues.append(
            {
                "severity": "warning",
                "type": "low_confidence",
                "image": row["_image"],
                "frame_id": row["_frame_id"],
                "instance_id": row.get("instance_id", ""),
                "reid_id": row["_predicted_id"],
                "score": round(row["_score"], 4),
                "detail": f"score below {low_score_threshold}",
            }
        )

    by_frame: dict[tuple[str, Any], list[dict]] = defaultdict(list)
    for row in rows:
        by_frame[(row["_camera_id"], row["_frame_id"])].append(row)
    duplicate_id_issues = 0
    for (_camera, _frame), frame_rows in by_frame.items():
        ids = [row["_predicted_id"] for row in frame_rows if row["_predicted_id"].upper() != "UNKNOWN"]
        duplicate_ids = [fish_id for fish_id, count in Counter(ids).items() if count > 1]
        for fish_id in duplicate_ids:
            duplicate_id_issues += 1
            example = next(row for row in frame_rows if row["_predicted_id"] == fish_id)
            issues.append(
                {
                    "severity": "error",
                    "type": "same_frame_duplicate_id",
                    "image": example["_image"],
                    "frame_id": example["_frame_id"],
                    "instance_id": example.get("instance_id", ""),
                    "reid_id": fish_id,
                    "score": round(example["_score"], 4),
                    "detail": f"{fish_id} appears multiple times in the same frame",
                }
            )

    missing_geometry = 0
    for row in rows:
        present = sum(1 for field in FISH_TRAIT_FIELDS if _trait(row, field) is not None)
        if present < len(FISH_TRAIT_FIELDS):
            missing_geometry += 1
            issues.append(
                {
                    "severity": "warning",
                    "type": "missing_geometry",
                    "image": row["_image"],
                    "frame_id": row["_frame_id"],
                    "instance_id": row.get("instance_id", ""),
                    "reid_id": row["_predicted_id"],
                    "score": round(row["_score"], 4),
                    "detail": f"{present}/{len(FISH_TRAIT_FIELDS)} geometry fields present",
                }
            )

    measurement_outliers = 0
    trait_stats = {}
    for fish_id in sorted(k for k in identity_counts if k and k.upper() != "UNKNOWN"):
        id_rows = [row for row in rows if row["_predicted_id"] == fish_id]
        for field, max_cv in [("total_length_cm", max_length_cv), ("width_cm", max_width_cv)]:
            values = [_trait(row, field) for row in id_rows]
            values = [v for v in values if v is not None]
            if len(values) < 3:
                continue
            mean = statistics.mean(values)
            stdev = statistics.pstdev(values)
            cv = stdev / mean if mean else 0.0
            trait_stats.setdefault(fish_id, {})[field] = {"mean": round(mean, 4), "std": round(stdev, 4), "cv": round(cv, 4)}
            if cv > max_cv:
                measurement_outliers += 1
                issues.append(
                    {
                        "severity": "warning",
                        "type": "measurement_instability",
                        "image": "",
                        "frame_id": "",
                        "instance_id": "",
                        "reid_id": fish_id,
                        "score": "",
                        "detail": f"{field} coefficient of variation {cv:.3f} exceeds {max_cv:.3f}",
                    }
                )

    status = "pass"
    if duplicate_id_issues:
        status = "fail"
    elif unknown_rows or low_score_rows or missing_geometry or measurement_outliers:
        status = "review"

    report = {
        "results_dir": str(results_dir),
        "frames": len(frames),
        "instances": len(rows),
        "known_observations": len(rows) - len(unknown_rows),
        "unknown_observations": len(unknown_rows),
        "low_confidence_threshold": low_score_threshold,
        "low_confidence_observations": len(low_score_rows),
        "duplicate_id_issues": duplicate_id_issues,
        "missing_geometry_issues": missing_geometry,
        "measurement_outlier_issues": measurement_outliers,
        "identity_counts": [{"reid_id": k, "count": v} for k, v in identity_counts.most_common()],
        "frames_with_no_instances": [frame for frame in frames if frame["instances"] == 0],
        "trait_stats": trait_stats,
        "issues_csv": str(output_dir / "production_inference_issues.csv"),
        "report_md": str(output_dir / "production_inference_audit.md"),
        "status": status,
        "top_issues": issues[:100],
    }
    write_json(output_dir / "production_inference_audit.json", report)
    _write_issue_csv(output_dir / "production_inference_issues.csv", issues)
    _write_markdown(output_dir / "production_inference_audit.md", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/deploy_inference/results"))
    parser.add_argument("--output", default=str(ROOT / "outputs/production_inference_audit"))
    parser.add_argument("--low-score-threshold", type=float, default=0.88)
    parser.add_argument("--max-length-cv", type=float, default=0.12)
    parser.add_argument("--max-width-cv", type=float, default=0.15)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_results(
                results=args.results,
                output=args.output,
                low_score_threshold=args.low_score_threshold,
                max_length_cv=args.max_length_cv,
                max_width_cv=args.max_width_cv,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

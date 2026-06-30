from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def _safe_fraction(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(count / total, 6)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _positive_number(value: Any) -> bool:
    try:
        return float(value) > 0.0
    except (TypeError, ValueError):
        return False


def validate_mask_geometry_import(
    dataset: str | Path,
    output_dir: str | Path,
    min_mask_fraction: float = 0.8,
    min_keypoint_fraction: float = 0.8,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output_dir = Path(output_dir)
    annotation_dir = dataset / "annotations"
    summary_path = dataset / "import_summary.json"
    import_summary = read_json(summary_path) if summary_path.exists() else {}

    errors: list[str] = []
    warnings: list[str] = []
    if not dataset.exists():
        errors.append(f"Dataset does not exist: {dataset}")
    if not annotation_dir.is_dir():
        errors.append(f"Missing annotations directory: {annotation_dir}")

    rows: list[dict[str, Any]] = []
    identities: set[str] = set()
    total_instances = 0
    segmentation_instances = 0
    mask_geometry_objects = 0
    mask_geometry_available = 0
    mask_axis_instances = 0
    length_keypoint_instances = 0
    width_keypoint_instances = 0
    mask_area_values: list[float] = []
    major_axis_values: list[float] = []
    minor_axis_values: list[float] = []
    geometry_sources: dict[str, int] = {}
    keypoint_sources: dict[str, int] = {}

    for anno_path in sorted(annotation_dir.glob("*.json")) if annotation_dir.is_dir() else []:
        try:
            payload = read_json(anno_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Cannot read {anno_path.name}: {exc}")
            continue
        instances = payload.get("instances", [])
        if not isinstance(instances, list):
            errors.append(f"{anno_path.name}: instances is not a list")
            continue
        for idx, inst in enumerate(instances):
            if not isinstance(inst, dict):
                errors.append(f"{anno_path.name} instance {idx}: instance is not an object")
                continue
            total_instances += 1
            fish_id = str(inst.get("fish_id", "")).strip()
            if fish_id:
                identities.add(fish_id)
            segmentation = inst.get("segmentation")
            if segmentation not in (None, [], {}):
                segmentation_instances += 1
            mask_geometry = inst.get("mask_geometry")
            if isinstance(mask_geometry, dict):
                mask_geometry_objects += 1
                if mask_geometry.get("mask_geometry_available") is True:
                    mask_geometry_available += 1
                    area = mask_geometry.get("mask_area_px")
                    major = mask_geometry.get("mask_major_axis_length_px")
                    minor = mask_geometry.get("mask_minor_axis_length_px")
                    if _positive_number(area):
                        mask_area_values.append(float(area))
                    if _positive_number(major):
                        major_axis_values.append(float(major))
                    if _positive_number(minor):
                        minor_axis_values.append(float(minor))
                    if _positive_number(major) and _positive_number(minor):
                        mask_axis_instances += 1
            length_keypoints = inst.get("length_keypoints")
            width_keypoints = inst.get("width_keypoints")
            has_length_keypoints = isinstance(length_keypoints, list) and len(length_keypoints) >= 2
            has_width_keypoints = isinstance(width_keypoints, list) and len(width_keypoints) >= 2
            if has_length_keypoints:
                length_keypoint_instances += 1
            if has_width_keypoints:
                width_keypoint_instances += 1
            geometry_source = str(inst.get("geometry_source", "missing"))
            keypoint_source = str(inst.get("keypoint_source", "missing"))
            geometry_sources[geometry_source] = geometry_sources.get(geometry_source, 0) + 1
            keypoint_sources[keypoint_source] = keypoint_sources.get(keypoint_source, 0) + 1
            rows.append(
                {
                    "annotation": anno_path.name,
                    "instance_index": idx,
                    "fish_id": fish_id,
                    "segmentation_present": segmentation not in (None, [], {}),
                    "mask_geometry_available": bool(
                        isinstance(mask_geometry, dict) and mask_geometry.get("mask_geometry_available") is True
                    ),
                    "geometry_source": geometry_source,
                    "keypoint_source": keypoint_source,
                    "mask_area_px": mask_geometry.get("mask_area_px") if isinstance(mask_geometry, dict) else "",
                    "mask_major_axis_length_px": mask_geometry.get("mask_major_axis_length_px")
                    if isinstance(mask_geometry, dict)
                    else "",
                    "mask_minor_axis_length_px": mask_geometry.get("mask_minor_axis_length_px")
                    if isinstance(mask_geometry, dict)
                    else "",
                    "length_keypoints_present": has_length_keypoints,
                    "width_keypoints_present": has_width_keypoints,
                }
            )

    mask_fraction = _safe_fraction(mask_geometry_available, total_instances)
    keypoint_fraction = _safe_fraction(
        min(length_keypoint_instances, width_keypoint_instances),
        total_instances,
    )
    mask_geometry_ready = (
        not errors
        and total_instances > 0
        and mask_fraction >= min_mask_fraction
        and keypoint_fraction >= min_keypoint_fraction
    )
    pseudo_id_warning = bool(import_summary.get("pseudo_id_warning"))
    if pseudo_id_warning:
        warnings.append(
            "Imported fish_id values appear to be pseudo/category identities; do not use this dataset as biological identity evidence."
        )
    if len(identities) < 2:
        warnings.append("Fewer than two identities were found; ReID training/evaluation claims require true individual IDs.")

    report = {
        "dataset": str(dataset),
        "import_summary_present": bool(import_summary),
        "instances": total_instances,
        "identities": len(identities),
        "identity_ids": sorted(identities),
        "segmentation_instances": segmentation_instances,
        "mask_geometry_objects": mask_geometry_objects,
        "mask_geometry_available": mask_geometry_available,
        "mask_axis_instances": mask_axis_instances,
        "length_keypoint_instances": length_keypoint_instances,
        "width_keypoint_instances": width_keypoint_instances,
        "mask_geometry_fraction": mask_fraction,
        "keypoint_fraction": keypoint_fraction,
        "mask_geometry_ready": mask_geometry_ready,
        "identity_claim_ready": (not pseudo_id_warning and len(identities) >= 2),
        "pseudo_id_warning": pseudo_id_warning,
        "geometry_sources": geometry_sources,
        "keypoint_sources": keypoint_sources,
        "mask_area_px_mean": round(mean(mask_area_values), 3) if mask_area_values else None,
        "mask_major_axis_px_mean": round(mean(major_axis_values), 3) if major_axis_values else None,
        "mask_minor_axis_px_mean": round(mean(minor_axis_values), 3) if minor_axis_values else None,
        "errors": errors,
        "warnings": warnings,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "mask_geometry_validation.json", report)
    _write_csv(output_dir / "mask_geometry_instances.csv", rows)
    md = [
        "# Mask Geometry Import Validation",
        "",
        f"- Dataset: `{dataset}`",
        f"- Instances: {total_instances}",
        f"- Segmentation instances: {segmentation_instances}",
        f"- Mask-geometry available: {mask_geometry_available} ({mask_fraction:.1%})",
        f"- Length/width keypoint coverage: {keypoint_fraction:.1%}",
        f"- Mask geometry ready: `{mask_geometry_ready}`",
        f"- Identity claim ready: `{report['identity_claim_ready']}`",
        "",
        "## Interpretation",
        "",
        "This validation checks whether imported COCO polygon masks were preserved and converted into measurement-ready geometry proxies.",
        "It does not validate biological individual identity unless true individual IDs are present.",
    ]
    if warnings:
        md.extend(["", "## Warnings", ""])
        md.extend(f"- {warning}" for warning in warnings)
    if errors:
        md.extend(["", "## Errors", ""])
        md.extend(f"- {error}" for error in errors)
    (output_dir / "mask_geometry_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate mask-derived geometry in an imported open-cohort dataset.")
    parser.add_argument("--dataset", required=True, help="Dataset root produced by 81_import_coco_to_open_cohort.py")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs/mask_geometry_validation"),
        help="Directory for JSON/CSV/Markdown validation outputs.",
    )
    parser.add_argument("--min-mask-fraction", type=float, default=0.8)
    parser.add_argument("--min-keypoint-fraction", type=float, default=0.8)
    args = parser.parse_args()
    report = validate_mask_geometry_import(
        dataset=args.dataset,
        output_dir=args.output_dir,
        min_mask_fraction=args.min_mask_fraction,
        min_keypoint_fraction=args.min_keypoint_fraction,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

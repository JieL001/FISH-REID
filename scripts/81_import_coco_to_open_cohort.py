from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import crop_xyxy, read_json, write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
GEOMETRY_FIELDS = [
    "total_length_cm",
    "body_length_cm",
    "body_height_cm",
    "caudal_peduncle_length_cm",
    "caudal_peduncle_height_cm",
    "eye_diameter_cm",
    "width_cm",
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def safe_name(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z_\-]+", "_", text.strip())
    return text.strip("_") or "unknown"


def find_image(image_root: Path, file_name: str) -> Path | None:
    direct = image_root / file_name
    if direct.exists():
        return direct
    name = Path(file_name).name
    matches = list(image_root.rglob(name))
    if matches:
        return matches[0]
    return None


def extract_identity(
    *,
    image_path: Path | None,
    file_name: str,
    ann: dict[str, Any],
    category_name: str,
    identity_regex: str | None,
    id_mode: str,
) -> str:
    if identity_regex:
        target = str(image_path or file_name)
        match = re.search(identity_regex, target)
        if match:
            if "id" in match.groupdict():
                return safe_name(match.group("id"))
            if match.groups():
                return safe_name(match.group(1))
    if id_mode == "parent":
        if image_path and image_path.parent.name:
            return safe_name(image_path.parent.name)
        return "UNKNOWN"
    if id_mode == "category":
        return safe_name(category_name)
    if id_mode == "image":
        return safe_name(Path(file_name).stem)
    if id_mode == "annotation":
        return f"ANN{int(ann.get('id', 0)):06d}"
    raise ValueError(f"Unsupported id mode: {id_mode}")


def bbox_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [x, y, x + w, y + h]


def proxy_geometry_from_bbox(bbox_xyxy: list[float], pixel_to_cm: float) -> dict[str, float]:
    x1, y1, x2, y2 = bbox_xyxy
    length = max(0.0, (x2 - x1) * pixel_to_cm)
    width = max(0.0, (y2 - y1) * pixel_to_cm)
    return {
        "total_length_cm": round(length, 3),
        "body_length_cm": round(length * 0.86, 3),
        "body_height_cm": round(width, 3),
        "caudal_peduncle_length_cm": round(length * 0.14, 3),
        "caudal_peduncle_height_cm": round(width * 0.35, 3),
        "eye_diameter_cm": round(max(width * 0.12, 0.01), 3),
        "width_cm": round(width, 3),
    }


def keypoints_from_bbox(bbox_xyxy: list[float]) -> tuple[list[list[float]], list[list[float]]]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return [[round(x1, 2), round(cy, 2)], [round(x2, 2), round(cy, 2)]], [
        [round(cx, 2), round(y1, 2)],
        [round(cx, 2), round(y2, 2)],
    ]


def _round_point(point: np.ndarray | list[float] | tuple[float, float]) -> list[float]:
    return [round(float(point[0]), 2), round(float(point[1]), 2)]


def segmentation_to_polygons(segmentation: Any) -> list[np.ndarray]:
    """Return COCO polygon contours as Nx2 float arrays.

    RLE masks are intentionally not decoded here to keep the importer dependency-free.
    Those annotations are still preserved in the raw `segmentation` field.
    """
    if not isinstance(segmentation, list):
        return []
    if not segmentation:
        return []
    if all(isinstance(v, (int, float)) for v in segmentation):
        candidates = [segmentation]
    else:
        candidates = [poly for poly in segmentation if isinstance(poly, list)]
    polygons: list[np.ndarray] = []
    for poly in candidates:
        if len(poly) < 6 or len(poly) % 2 != 0:
            continue
        arr = np.asarray(poly, dtype="float32").reshape(-1, 2)
        if arr.shape[0] >= 3:
            polygons.append(arr)
    return polygons


def mask_geometry_from_segmentation(segmentation: Any, pixel_to_cm: float) -> dict[str, Any] | None:
    polygons = segmentation_to_polygons(segmentation)
    if not polygons:
        if segmentation is not None:
            return {"segmentation_type": type(segmentation).__name__, "mask_geometry_available": False}
        return None

    points = np.concatenate(polygons, axis=0)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    area_px = float(sum(abs(cv2.contourArea(poly.astype("float32"))) for poly in polygons))
    centroid = points.mean(axis=0)

    centered = points - centroid
    if len(points) >= 3 and float(np.sum(centered * centered)) > 1e-6:
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        major_vec = eigvecs[:, order[0]]
        minor_vec = eigvecs[:, order[1]]
        major_proj = centered @ major_vec
        minor_proj = centered @ minor_vec
        major_min = float(major_proj.min())
        major_max = float(major_proj.max())
        minor_min = float(minor_proj.min())
        minor_max = float(minor_proj.max())
        major_len_px = max(0.0, major_max - major_min)
        minor_len_px = max(0.0, minor_max - minor_min)
        length_keypoints = [
            _round_point(centroid + major_min * major_vec),
            _round_point(centroid + major_max * major_vec),
        ]
        width_keypoints = [
            _round_point(centroid + minor_min * minor_vec),
            _round_point(centroid + minor_max * minor_vec),
        ]
        orientation_deg = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])))
    else:
        major_len_px = float(x_max - x_min)
        minor_len_px = float(y_max - y_min)
        cy = float((y_min + y_max) / 2.0)
        cx = float((x_min + x_max) / 2.0)
        length_keypoints = [[round(float(x_min), 2), round(cy, 2)], [round(float(x_max), 2), round(cy, 2)]]
        width_keypoints = [[round(cx, 2), round(float(y_min), 2)], [round(cx, 2), round(float(y_max), 2)]]
        orientation_deg = 0.0

    return {
        "segmentation_type": "polygon",
        "mask_geometry_available": True,
        "mask_area_px": round(area_px, 3),
        "mask_area_cm2": round(area_px * pixel_to_cm * pixel_to_cm, 3),
        "mask_bbox_xyxy": [round(float(x_min), 2), round(float(y_min), 2), round(float(x_max), 2), round(float(y_max), 2)],
        "mask_centroid_xy": _round_point(centroid),
        "mask_major_axis_length_px": round(float(major_len_px), 3),
        "mask_minor_axis_length_px": round(float(minor_len_px), 3),
        "mask_major_axis_length_cm": round(float(major_len_px) * pixel_to_cm, 3),
        "mask_minor_axis_length_cm": round(float(minor_len_px) * pixel_to_cm, 3),
        "mask_orientation_deg": round(orientation_deg, 3),
        "mask_length_keypoints": length_keypoints,
        "mask_width_keypoints": width_keypoints,
    }


def proxy_geometry_from_mask(mask_geometry: dict[str, Any]) -> dict[str, float]:
    length = float(mask_geometry.get("mask_major_axis_length_cm") or 0.0)
    width = float(mask_geometry.get("mask_minor_axis_length_cm") or 0.0)
    return {
        "total_length_cm": round(length, 3),
        "body_length_cm": round(length * 0.86, 3),
        "body_height_cm": round(width, 3),
        "caudal_peduncle_length_cm": round(length * 0.14, 3),
        "caudal_peduncle_height_cm": round(width * 0.35, 3),
        "eye_diameter_cm": round(max(width * 0.12, 0.01), 3),
        "width_cm": round(width, 3),
    }


def open_cohort_protocol(targets: dict[str, Any] | None = None) -> dict[str, Any]:
    default_targets = {
        "known_identities": 50,
        "instances": 1000,
        "sessions": 10,
        "cameras": 2,
        "tracklets": 50,
        "months": 1.0,
        "geometry_fraction": 0.8,
        "new_or_unknown_events": 1,
        "retirement_events": 1,
    }
    if targets:
        default_targets.update(targets)
    return {
        "name": "imported_coco_open_cohort_protocol",
        "scope": "Imported COCO-style detection/segmentation data for open-cohort identity-maintenance validation.",
        "target_minimums": default_targets,
        "identity_states": ["active", "new_candidate", "retired", "unknown"],
        "evaluation_protocols": [
            "open_set_unseen_identity",
            "open_cohort_new_and_retired_events",
            "tracklet_identity_maintenance",
            "longitudinal_growth_drift",
        ],
    }


def convert_coco_to_open_cohort(
    coco_json: str | Path,
    image_root: str | Path,
    output: str | Path,
    *,
    identity_regex: str | None = None,
    id_mode: str = "parent",
    session_id: str = "S001",
    date: str = "2026-01-01",
    tank_id: str = "T01",
    camera_id: str = "c1",
    pixel_to_cm: float = 0.05,
    copy_images: bool = True,
    crop_reference: bool = True,
    limit_images: int | None = None,
) -> dict[str, Any]:
    coco_json = Path(coco_json)
    image_root = Path(image_root)
    output = Path(output)
    payload = read_json(coco_json)

    images = payload.get("images", [])
    annotations = payload.get("annotations", [])
    categories = {
        int(cat.get("id")): str(cat.get("name", f"cat_{cat.get('id')}"))
        for cat in payload.get("categories", [])
        if cat.get("id") is not None
    }
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        if ann.get("image_id") is not None:
            annotations_by_image[int(ann["image_id"])].append(ann)

    output_images = output / "images"
    output_annos = output / "annotations"
    output_refs = output / "reference_crops"
    output_meta = output / "metadata"
    for path in [output_images, output_annos, output_refs, output_meta]:
        path.mkdir(parents=True, exist_ok=True)

    rows_sessions = [
        {
            "session_id": session_id,
            "date": date,
            "start_time": "00:00:00",
            "end_time": "23:59:59",
            "tank_id": tank_id,
            "camera_id": camera_id,
            "video_file": "",
            "notes": f"Imported from {coco_json.name}",
        }
    ]
    converted_images = 0
    converted_instances = 0
    missing_images: list[str] = []
    identity_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    annotation_files: list[str] = []
    segmentation_instances = 0
    mask_geometry_instances = 0
    pseudo_id_warning = id_mode in {"category", "image", "annotation"} and identity_regex is None

    for frame_index, image in enumerate(images, start=1):
        if limit_images is not None and converted_images >= limit_images:
            break
        image_id = int(image.get("id"))
        file_name = str(image.get("file_name") or image.get("name") or f"{image_id}.jpg")
        src_image = find_image(image_root, file_name)
        if src_image is None:
            missing_images.append(file_name)
            continue
        dst_name = f"{session_id}_{camera_id}_{frame_index:06d}_{Path(file_name).name}"
        dst_image = output_images / dst_name
        if copy_images:
            shutil.copy2(src_image, dst_image)
        else:
            if not dst_image.exists():
                dst_image.write_text(str(src_image), encoding="utf-8")

        image_array = cv2.imread(str(src_image)) if crop_reference else None
        instances: list[dict[str, Any]] = []
        for local_idx, ann in enumerate(annotations_by_image.get(image_id, [])):
            if ann.get("bbox") is None:
                continue
            bbox_xyxy = bbox_to_xyxy(ann["bbox"])
            category_name = categories.get(int(ann.get("category_id", -1)), "fish")
            fish_id = extract_identity(
                image_path=src_image,
                file_name=file_name,
                ann=ann,
                category_name=category_name,
                identity_regex=identity_regex,
                id_mode=id_mode,
            )
            if fish_id.upper() in {"UNKNOWN", "NONE", "NULL"}:
                identity_state = "unknown"
                fish_id_value: str | None = None
            else:
                identity_state = "active"
                fish_id_value = fish_id
                identity_counts[fish_id] += 1
            category_counts[category_name] += 1
            length_keypoints, width_keypoints = keypoints_from_bbox(bbox_xyxy)
            bbox_geometry = proxy_geometry_from_bbox(bbox_xyxy, pixel_to_cm)
            segmentation = ann.get("segmentation")
            mask_geometry = mask_geometry_from_segmentation(segmentation, pixel_to_cm) if segmentation is not None else None
            geometry = dict(bbox_geometry)
            geometry_source = "bbox_proxy_scale"
            keypoint_source = "bbox_proxy"
            if segmentation is not None:
                segmentation_instances += 1
            if mask_geometry and mask_geometry.get("mask_geometry_available"):
                mask_geometry_instances += 1
                geometry = proxy_geometry_from_mask(mask_geometry)
                length_keypoints = mask_geometry["mask_length_keypoints"]
                width_keypoints = mask_geometry["mask_width_keypoints"]
                geometry_source = "segmentation_polygon_proxy_scale"
                keypoint_source = "segmentation_pca_proxy"
            instance = {
                "instance_id": local_idx,
                "source_annotation_id": ann.get("id"),
                "tracklet_id": f"{session_id}_{camera_id}_{fish_id or 'UNKNOWN'}_{frame_index:06d}_{local_idx:02d}",
                "fish_id": fish_id_value,
                "identity_state": identity_state,
                "category": category_name,
                "bbox_xyxy": [round(v, 2) for v in bbox_xyxy],
                "length_keypoints": length_keypoints,
                "width_keypoints": width_keypoints,
                "geometry": geometry,
                "geometry_source": geometry_source,
                "keypoint_source": keypoint_source,
                "bbox_proxy_geometry": bbox_geometry,
            }
            if segmentation is not None:
                instance["segmentation"] = segmentation
            if mask_geometry:
                instance["mask_geometry"] = mask_geometry
            instances.append(instance)

            if crop_reference and image_array is not None and fish_id_value:
                crop = crop_xyxy(image_array, bbox_xyxy)
                ref_dir = output_refs / fish_id_value
                ref_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ref_dir / f"{Path(dst_name).stem}_{local_idx:02d}.jpg"), crop)

        annotation = {
            "image": dst_name,
            "source_image": str(src_image),
            "source_coco_json": str(coco_json),
            "session_id": session_id,
            "timestamp": f"{date}T00:00:00",
            "tank_id": tank_id,
            "camera_id": camera_id,
            "frame_id": frame_index,
            "instances": instances,
        }
        anno_path = output_annos / f"{Path(dst_name).stem}.json"
        write_json(anno_path, annotation)
        annotation_files.append(str(anno_path.relative_to(output)))
        converted_images += 1
        converted_instances += len(instances)

    event_rows = []
    for idx, fish_id in enumerate(sorted(identity_counts), start=1):
        event_rows.append(
            {
                "event_id": f"E{idx:04d}",
                "fish_id": fish_id,
                "event_type": "enrollment",
                "effective_session_id": session_id,
                "effective_date": date,
                "source": "imported_coco_annotation",
                "notes": "Imported identity; verify whether this is a true individual ID or pseudo ID.",
            }
        )

    write_csv(output_meta / "capture_sessions.csv", rows_sessions)
    write_csv(output_meta / "cohort_events.csv", event_rows)
    write_json(output_meta / "open_cohort_protocol.json", open_cohort_protocol())

    readme = [
        "# Imported open-cohort dataset",
        "",
        f"- Source COCO JSON: `{coco_json}`",
        f"- Source image root: `{image_root}`",
        f"- ID mode: `{id_mode}`",
        f"- Identity regex: `{identity_regex or ''}`",
        f"- Converted images: `{converted_images}`",
        f"- Converted instances: `{converted_instances}`",
        f"- Identities: `{len(identity_counts)}`",
        f"- Instances with segmentation: `{segmentation_instances}`",
        f"- Instances with mask-derived geometry: `{mask_geometry_instances}`",
        "",
        "## Important scope note",
        "",
        "This importer can create pseudo IDs from category, image name, annotation ID,",
        "or parent folder when real individual IDs are not present. Pseudo IDs are useful",
        "for pipeline debugging, but they are not valid evidence for biological",
        "individual identity maintenance. For real open-cohort claims, provide stable",
        "fish IDs, session metadata, new-fish events, retired-fish events, and",
        "multi-session/camera coverage.",
    ]
    (output / "README_IMPORTED_DATASET.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    summary = {
        "importer": "coco_to_open_cohort",
        "source_coco_json": str(coco_json),
        "source_image_root": str(image_root),
        "output": str(output),
        "id_mode": id_mode,
        "identity_regex": identity_regex,
        "copy_images": copy_images,
        "crop_reference": crop_reference,
        "converted_images": converted_images,
        "converted_instances": converted_instances,
        "segmentation_instances": segmentation_instances,
        "mask_geometry_instances": mask_geometry_instances,
        "identities": len(identity_counts),
        "identity_counts": dict(identity_counts),
        "category_counts": dict(category_counts),
        "missing_images": missing_images[:100],
        "missing_image_count": len(missing_images),
        "annotation_files": annotation_files[:20],
        "geometry_fields": GEOMETRY_FIELDS,
        "pseudo_id_warning": pseudo_id_warning,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "next_steps": [
            f"python scripts/78_validate_open_cohort_study.py --dataset {output}",
            "Use --identity-regex with a true individual-ID pattern before making real identity claims.",
        ],
    }
    write_json(output / "import_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-json", required=True, help="COCO instances JSON file.")
    parser.add_argument("--image-root", required=True, help="Directory containing COCO images.")
    parser.add_argument("--output", required=True, help="Output open-cohort dataset directory.")
    parser.add_argument("--identity-regex", default=None, help="Regex extracting an ID from image path. Named group (?P<id>...) is preferred.")
    parser.add_argument(
        "--id-mode",
        default="parent",
        choices=["parent", "category", "image", "annotation"],
        help="Fallback pseudo-ID source if --identity-regex is not provided or does not match.",
    )
    parser.add_argument("--session-id", default="S001")
    parser.add_argument("--date", default="2026-01-01")
    parser.add_argument("--tank-id", default="T01")
    parser.add_argument("--camera-id", default="c1")
    parser.add_argument("--pixel-to-cm", type=float, default=0.05)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--no-copy-images", action="store_true")
    parser.add_argument("--no-crop-reference", action="store_true")
    args = parser.parse_args()
    summary = convert_coco_to_open_cohort(
        args.coco_json,
        args.image_root,
        args.output,
        identity_regex=args.identity_regex,
        id_mode=args.id_mode,
        session_id=args.session_id,
        date=args.date,
        tank_id=args.tank_id,
        camera_id=args.camera_id,
        pixel_to_cm=args.pixel_to_cm,
        copy_images=not args.no_copy_images,
        crop_reference=not args.no_crop_reference,
        limit_images=args.limit_images,
    )
    console_summary = {
        "output": str(Path(args.output)),
        "converted_images": summary.get("converted_images"),
        "converted_instances": summary.get("converted_instances"),
        "segmentation_instances": summary.get("segmentation_instances"),
        "mask_geometry_instances": summary.get("mask_geometry_instances"),
        "identities": summary.get("identities"),
        "pseudo_id_warning": summary.get("pseudo_id_warning"),
    }
    # Keep stdout ASCII-safe for Windows conda run; full Unicode paths are in JSON files.
    print(json.dumps(console_summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import read_json, write_json


CANONICAL_WIDTH = 256
CANONICAL_HEIGHT = 128


def _point(value: Any) -> np.ndarray | None:
    if value is None or len(value) != 2:
        return None
    try:
        return np.asarray([float(value[0]), float(value[1])], dtype="float32")
    except (TypeError, ValueError):
        return None


def _canonical_annotation(inst: dict[str, Any], image_name: str, width: int, height: int) -> dict[str, Any]:
    geometry = dict(inst.get("geometry") or inst.get("metrics") or {})
    length_y = height * 0.50
    width_x = width * 0.50
    return {
        "image": image_name,
        "camera_id": inst.get("camera_id", "c1"),
        "frame_id": int(inst.get("frame_id", 0) or 0),
        "instances": [
            {
                "instance_id": 0,
                "fish_id": inst.get("fish_id") or inst.get("source_fish_id") or "",
                "bbox_xyxy": [0, 0, width, height],
                "length_keypoints": [[round(width * 0.08, 2), round(length_y, 2)], [round(width * 0.92, 2), round(length_y, 2)]],
                "width_keypoints": [[round(width_x, 2), round(height * 0.18, 2)], [round(width_x, 2), round(height * 0.82, 2)]],
                "length_cm": inst.get("length_cm") or geometry.get("total_length_cm"),
                "width_cm": inst.get("width_cm") or geometry.get("width_cm") or geometry.get("body_height_cm"),
                "geometry": geometry,
                "source_image": inst.get("image", ""),
                "source_instance_id": inst.get("instance_id", ""),
                "canonicalized": True,
            }
        ],
    }


def canonicalize_fish_instance(
    image_bgr: np.ndarray,
    inst: dict[str, Any],
    output_size: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT),
) -> tuple[np.ndarray | None, dict[str, Any]]:
    width, height = output_size
    length_points = inst.get("length_keypoints") or []
    width_points = inst.get("width_keypoints") or []
    if len(length_points) != 2 or len(width_points) != 2:
        return None, {"status": "missing_keypoints"}

    p0 = _point(length_points[0])
    p1 = _point(length_points[1])
    q0 = _point(width_points[0])
    q1 = _point(width_points[1])
    if p0 is None or p1 is None or q0 is None or q1 is None:
        return None, {"status": "invalid_keypoints"}

    length_px = float(np.linalg.norm(p1 - p0))
    width_px = float(np.linalg.norm(q1 - q0))
    if length_px < 5 or width_px < 3:
        return None, {"status": "degenerate_keypoints", "length_px": length_px, "width_px": width_px}

    # Keep annotation order along the fish long axis. Use the image-upper width
    # endpoint as the dorsal reference for a deterministic affine frame.
    q_top = q0 if q0[1] <= q1[1] else q1
    src = np.asarray([p0, p1, q_top], dtype="float32")
    dst = np.asarray(
        [
            [width * 0.08, height * 0.50],
            [width * 0.92, height * 0.50],
            [width * 0.50, height * 0.18],
        ],
        dtype="float32",
    )
    transform = cv2.getAffineTransform(src, dst)
    canonical = cv2.warpAffine(
        image_bgr,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return canonical, {
        "status": "ok",
        "length_px": round(length_px, 4),
        "width_px": round(width_px, 4),
        "output_width": width,
        "output_height": height,
    }


def export_canonical_dataset(
    dataset: str | Path,
    output: str | Path,
    output_size: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT),
    max_reference_per_id: int | None = None,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    image_out = output / "images"
    anno_out = output / "annotations"
    ref_out = output / "reference_crops"
    for path in (image_out, anno_out, ref_out):
        path.mkdir(parents=True, exist_ok=True)

    width, height = output_size
    exported = 0
    skipped = 0
    reference_counts: dict[str, int] = {}
    identities: set[str] = set()
    status_counts: dict[str, int] = {}

    for anno_path in sorted((dataset / "annotations").glob("*.json")):
        payload = read_json(anno_path)
        image_name = payload.get("image") or f"{anno_path.stem}.jpg"
        image_path = dataset / "images" / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            status_counts["missing_image"] = status_counts.get("missing_image", 0) + 1
            continue
        for idx, inst in enumerate(payload.get("instances", [])):
            inst = dict(inst)
            inst.setdefault("image", image_name)
            inst.setdefault("camera_id", payload.get("camera_id", "c1"))
            inst.setdefault("frame_id", payload.get("frame_id", 0))
            inst.setdefault("instance_id", idx)
            fish_id = str(inst.get("fish_id") or inst.get("source_fish_id") or "").strip()
            canonical, meta = canonicalize_fish_instance(image, inst, output_size=output_size)
            status = str(meta.get("status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
            if canonical is None or not fish_id:
                skipped += 1
                continue
            out_name = f"{Path(image_name).stem}_i{int(inst.get('instance_id', idx)):02d}.jpg"
            cv2.imwrite(str(image_out / out_name), canonical)
            write_json(anno_out / f"{Path(out_name).stem}.json", _canonical_annotation(inst, out_name, width, height))
            identities.add(fish_id)
            count = reference_counts.get(fish_id, 0)
            if max_reference_per_id is None or count < max_reference_per_id:
                fish_ref = ref_out / fish_id
                fish_ref.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(fish_ref / out_name), canonical)
                reference_counts[fish_id] = count + 1
            exported += 1

    source_manifest = dataset / "dataset_manifest.json"
    manifest = {
        "name": "canonicalized_fish_measurement_reid",
        "source_dataset": str(dataset),
        "canonical_width": width,
        "canonical_height": height,
        "images": exported,
        "identities": sorted(identities),
        "reference_counts": reference_counts,
        "status_counts": status_counts,
        "skipped_instances": skipped,
        "canonicalization": "affine_head_tail_body_width",
    }
    if source_manifest.exists():
        source_payload = read_json(source_manifest)
        if source_payload.get("new_id_for_open_set_demo") in identities:
            manifest["new_id_for_open_set_demo"] = source_payload["new_id_for_open_set_demo"]
    write_json(output / "dataset_manifest.json", manifest)
    (output / "README_DATASET.md").write_text(
        "Canonicalized fish-body dataset generated from length and width keypoints.\n",
        encoding="utf-8",
    )
    return manifest

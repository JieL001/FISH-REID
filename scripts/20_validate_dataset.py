from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.geometry import FISH_TRAIT_FIELDS
from fish_industrial.utils import list_images, read_json, write_json


def _is_bbox(value) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    try:
        x1, y1, x2, y2 = [float(v) for v in value]
    except (TypeError, ValueError):
        return False
    return x2 > x1 and y2 > y1


def _is_keypoints(value) -> bool:
    if not isinstance(value, list) or len(value) != 2:
        return False
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            return False
        try:
            float(point[0])
            float(point[1])
        except (TypeError, ValueError):
            return False
    return True


def validate_dataset(dataset: str | Path, output: str | Path | None = None) -> dict:
    dataset = Path(dataset)
    image_dir = dataset / "images"
    anno_dir = dataset / "annotations"
    ref_dir = dataset / "reference_crops"
    errors: list[str] = []
    warnings: list[str] = []

    if not image_dir.is_dir():
        errors.append(f"Missing images directory: {image_dir}")
    if not anno_dir.is_dir():
        errors.append(f"Missing annotations directory: {anno_dir}")
    if not ref_dir.is_dir():
        warnings.append(f"Missing reference_crops directory: {ref_dir}")

    images = list_images(image_dir) if image_dir.is_dir() else []
    image_names = {p.name for p in images}
    annotations = sorted(anno_dir.glob("*.json")) if anno_dir.is_dir() else []
    annotation_images = set()
    fish_ids = set()
    geometry_fields = set()
    instance_count = 0
    id_instance_counts = Counter()
    id_frame_counts: dict[str, set[int]] = defaultdict(set)
    id_camera_counts: dict[str, set[str]] = defaultdict(set)
    image_instance_counts = Counter()
    split_counts = Counter()
    split_id_counts: dict[str, Counter] = {"train": Counter(), "query": Counter(), "gallery": Counter()}
    geometry_complete_count = 0
    bbox_area_values = []

    frame_ids = []
    for anno_path in annotations:
        try:
            payload = read_json(anno_path)
        except Exception:  # noqa: BLE001
            continue
        try:
            frame_ids.append(int(payload.get("frame_id", 0)))
        except (TypeError, ValueError):
            frame_ids.append(0)
    max_frame = max(frame_ids, default=0)

    def split_name(frame_id: int) -> str:
        if max_frame <= 0:
            return "train"
        ratio = frame_id / max_frame
        if ratio < 0.70:
            return "train"
        if ratio < 0.85:
            return "query"
        return "gallery"

    for anno_path in annotations:
        try:
            payload = read_json(anno_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Cannot read {anno_path}: {exc}")
            continue
        image_name = payload.get("image")
        if not image_name:
            errors.append(f"{anno_path.name}: missing image field")
            continue
        annotation_images.add(image_name)
        if image_name not in image_names:
            errors.append(f"{anno_path.name}: image not found under images/: {image_name}")
        if "instances" not in payload or not isinstance(payload["instances"], list):
            errors.append(f"{anno_path.name}: missing instances list")
            continue
        try:
            frame_id = int(payload.get("frame_id", 0))
        except (TypeError, ValueError):
            frame_id = 0
            warnings.append(f"{anno_path.name}: frame_id is not an integer; split statistics may be unreliable")
        anno_camera = str(payload.get("camera_id", "c1"))
        split = split_name(frame_id)
        split_counts[split] += 1
        image_instance_counts[image_name] = len(payload["instances"])
        for idx, inst in enumerate(payload["instances"]):
            prefix = f"{anno_path.name} instance {idx}"
            instance_count += 1
            fish_id = inst.get("fish_id")
            if fish_id:
                fish_id = str(fish_id)
                fish_ids.add(fish_id)
                id_instance_counts[fish_id] += 1
                id_frame_counts[fish_id].add(frame_id)
                id_camera_counts[fish_id].add(str(inst.get("camera_id", anno_camera)))
                split_id_counts[split][fish_id] += 1
            else:
                warnings.append(f"{prefix}: missing fish_id")
            bbox = inst.get("bbox_xyxy")
            if not _is_bbox(bbox):
                errors.append(f"{prefix}: invalid bbox_xyxy")
            else:
                x1, y1, x2, y2 = [float(v) for v in bbox]
                bbox_area_values.append((x2 - x1) * (y2 - y1))
            if not _is_keypoints(inst.get("length_keypoints")) and "length_cm" not in inst:
                errors.append(f"{prefix}: need length_keypoints or length_cm")
            if not _is_keypoints(inst.get("width_keypoints")) and "width_cm" not in inst:
                errors.append(f"{prefix}: need width_keypoints or width_cm")
            geometry = inst.get("geometry") or inst.get("metrics") or {}
            if isinstance(geometry, dict):
                geometry_fields.update(k for k in geometry if k in FISH_TRAIT_FIELDS or k.endswith("_cm"))
                if all(field in geometry for field in FISH_TRAIT_FIELDS):
                    geometry_complete_count += 1

    missing_annotations = sorted(image_names - annotation_images)
    if missing_annotations:
        warnings.append(f"{len(missing_annotations)} images have no annotation JSON.")

    reference_ids = []
    reference_samples = {}
    if ref_dir.is_dir():
        for fish_dir in sorted(p for p in ref_dir.iterdir() if p.is_dir()):
            crops = list_images(fish_dir)
            reference_ids.append(fish_dir.name)
            reference_samples[fish_dir.name] = len(crops)
            if not crops:
                warnings.append(f"Reference identity has no crops: {fish_dir.name}")
    missing_ref = sorted(fish_ids - set(reference_ids))
    if missing_ref:
        warnings.append(f"{len(missing_ref)} annotated fish IDs are missing from reference_crops/: {missing_ref[:10]}")

    low_sample_ids = {fish_id: count for fish_id, count in id_instance_counts.items() if count < 5}
    if low_sample_ids:
        warnings.append(f"{len(low_sample_ids)} fish IDs have fewer than 5 annotated instances.")

    query_ids = set(split_id_counts["query"])
    gallery_ids = set(split_id_counts["gallery"])
    train_ids = set(split_id_counts["train"])
    query_without_gallery = sorted(query_ids - gallery_ids)
    gallery_without_query = sorted(gallery_ids - query_ids)
    train_without_eval = sorted(train_ids - (query_ids | gallery_ids))
    if query_without_gallery:
        warnings.append(f"{len(query_without_gallery)} query IDs have no gallery positives: {query_without_gallery[:10]}")
    if gallery_without_query:
        warnings.append(f"{len(gallery_without_query)} gallery IDs have no query samples: {gallery_without_query[:10]}")
    if train_without_eval:
        warnings.append(f"{len(train_without_eval)} train IDs have no query/gallery samples: {train_without_eval[:10]}")

    trainable_reid_ids = sorted(train_ids & query_ids & gallery_ids)
    open_set_candidate_ids = sorted((query_ids | gallery_ids) - train_ids)
    deployment_ready = len(errors) == 0 and len(reference_ids) > 0
    reid_training_ready = len(errors) == 0 and len(trainable_reid_ids) >= 2
    measurement_training_ready = len(errors) == 0 and instance_count > 0
    geometry_completeness = geometry_complete_count / instance_count if instance_count else 0.0

    report = {
        "dataset": str(dataset),
        "valid": len(errors) == 0,
        "images": len(images),
        "annotations": len(annotations),
        "instances": instance_count,
        "fish_ids": sorted(fish_ids),
        "identity_count": len(fish_ids),
        "reference_identity_count": len(reference_ids),
        "reference_samples": reference_samples,
        "identity_instance_counts": dict(sorted(id_instance_counts.items())),
        "identity_frame_counts": {k: len(v) for k, v in sorted(id_frame_counts.items())},
        "identity_camera_counts": {k: len(v) for k, v in sorted(id_camera_counts.items())},
        "image_instance_count_min": min(image_instance_counts.values(), default=0),
        "image_instance_count_max": max(image_instance_counts.values(), default=0),
        "split_image_counts": dict(split_counts),
        "split_identity_counts": {split: len(counter) for split, counter in split_id_counts.items()},
        "trainable_reid_identity_count": len(trainable_reid_ids),
        "trainable_reid_ids": trainable_reid_ids,
        "open_set_candidate_ids": open_set_candidate_ids,
        "query_without_gallery_ids": query_without_gallery,
        "gallery_without_query_ids": gallery_without_query,
        "geometry_complete_instances": geometry_complete_count,
        "geometry_completeness": round(geometry_completeness, 4),
        "geometry_fields": sorted(geometry_fields),
        "bbox_area_min": min(bbox_area_values, default=None),
        "bbox_area_max": max(bbox_area_values, default=None),
        "deployment_ready": deployment_ready,
        "reid_training_ready": reid_training_ready,
        "measurement_training_ready": measurement_training_ready,
        "errors": errors,
        "warnings": warnings,
    }
    if output:
        write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/dataset_validation_report.json"))
    args = parser.parse_args()
    print(validate_dataset(args.dataset, args.output))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json
from fish_industrial.geometry import FISH_TRAIT_FIELDS


def _safe_crop(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(w - 1, x1))
    x2 = max(1, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(1, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def _split_name(frame_id: int, max_frame: int) -> str:
    if max_frame <= 0:
        return "train"
    ratio = frame_id / max_frame
    if ratio < 0.70:
        return "train"
    if ratio < 0.85:
        return "query"
    return "gallery"


def _yolo_pose_line(inst: dict, image_shape) -> str:
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in inst["bbox_xyxy"]]
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    keypoints = inst["length_keypoints"] + inst["width_keypoints"]
    values = [0, cx, cy, bw, bh]
    for x, y in keypoints:
        values.extend([float(x) / w, float(y) / h, 2])
    return " ".join(str(int(v)) if isinstance(v, int) else f"{v:.6f}" for v in values)


def export_training_sets(dataset: str | Path, output: str | Path) -> dict:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    image_dir = dataset / "images"
    anno_dir = dataset / "annotations"
    fastreid_root = output / "fastreid_market"
    yolo_root = output / "measurement_yolo_pose"
    for sub in ["bounding_box_train", "query", "bounding_box_test"]:
        (fastreid_root / sub).mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    annotations = sorted(anno_dir.glob("*.json"))
    max_frame = max((int(read_json(p).get("frame_id", 0)) for p in annotations), default=0)
    fish_ids = sorted(
        {
            inst["fish_id"]
            for p in annotations
            for inst in read_json(p).get("instances", [])
            if inst.get("fish_id")
        }
    )
    id_map = {fish_id: idx + 1 for idx, fish_id in enumerate(fish_ids)}
    counts = {"reid_crops": 0, "measurement_images": 0, "measurement_labels": 0}
    geometry_fields = set()

    for anno_path in annotations:
        anno = read_json(anno_path)
        image_path = image_dir / anno["image"]
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        frame_id = int(anno.get("frame_id", 0))
        split = _split_name(frame_id, max_frame)
        yolo_split = "train" if split == "train" else "val"
        shutil.copy2(image_path, yolo_root / "images" / yolo_split / image_path.name)
        counts["measurement_images"] += 1

        yolo_lines = []
        for inst in anno.get("instances", []):
            fish_id = inst["fish_id"]
            pid = id_map[fish_id]
            crop = _safe_crop(image, inst["bbox_xyxy"])
            if crop is not None:
                cam = str(inst.get("camera_id", anno.get("camera_id", "c1"))).replace("c", "")
                name = f"{pid:04d}_c{cam}s1_f{frame_id:06d}_i{int(inst.get('instance_id', 0)):02d}.jpg"
                reid_sub = "bounding_box_train" if split == "train" else ("query" if split == "query" else "bounding_box_test")
                cv2.imwrite(str(fastreid_root / reid_sub / name), crop)
                counts["reid_crops"] += 1
            geometry = inst.get("geometry") or inst.get("metrics") or {}
            geometry_fields.update(k for k in geometry if k in FISH_TRAIT_FIELDS or not k.endswith("_px"))
            yolo_lines.append(_yolo_pose_line(inst, image.shape))

        label_path = yolo_root / "labels" / yolo_split / f"{image_path.stem}.txt"
        label_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        counts["measurement_labels"] += 1

    write_json(output / "id_map.json", id_map)
    (yolo_root / "dataset.yaml").write_text(
        "\n".join(
            [
                f"path: {yolo_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: fish",
                "kpt_shape: [4, 3]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "dataset": str(dataset),
        "output": str(output),
        "identities": len(id_map),
        "id_map": id_map,
        "geometry_fields": sorted(geometry_fields),
        **counts,
    }
    write_json(output / "export_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/demo_training_export"))
    args = parser.parse_args()
    print(export_training_sets(args.dataset, args.output))


if __name__ == "__main__":
    main()

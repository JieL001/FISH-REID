from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _polygon_bbox(poly: list[float]) -> list[float]:
    xs = poly[0::2]
    ys = poly[1::2]
    x_min = min(xs)
    y_min = min(ys)
    return [x_min, y_min, max(xs) - x_min, max(ys) - y_min]


def _polygon_area(poly: list[float]) -> float:
    arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    return float(abs(cv2.contourArea(arr)))


def make_mask_geometry_fixture(output: str | Path, overwrite: bool = False) -> dict[str, Any]:
    output = Path(output)
    if output.exists() and overwrite:
        shutil.rmtree(output)
    image_dir = output / "images"
    annotation_dir = output / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    categories = [{"id": 1, "name": "fixture_fish"}]
    ann_id = 1

    specs = [
        {
            "file_name": "fixture_mask_0001.jpg",
            "body": [78, 68, 310, 54, 382, 102, 314, 152, 86, 142, 38, 104],
            "color": (45, 118, 215),
        },
        {
            "file_name": "fixture_mask_0002.jpg",
            "body": [58, 92, 278, 70, 374, 120, 284, 174, 64, 158, 28, 122],
            "color": (70, 146, 190),
        },
    ]
    for image_id, spec in enumerate(specs, start=1):
        canvas = np.full((220, 430, 3), (232, 238, 240), dtype=np.uint8)
        poly = np.asarray(spec["body"], dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(canvas, [poly], spec["color"])
        cv2.polylines(canvas, [poly], isClosed=True, color=(30, 72, 105), thickness=2)
        cv2.circle(canvas, tuple(poly[0]), 5, (255, 255, 255), -1)
        image_path = image_dir / spec["file_name"]
        cv2.imwrite(str(image_path), canvas)
        images.append({"id": image_id, "file_name": spec["file_name"], "width": 430, "height": 220})
        segmentation = [float(v) for v in spec["body"]]
        annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(v, 3) for v in _polygon_bbox(segmentation)],
                "area": round(_polygon_area(segmentation), 3),
                "segmentation": [segmentation],
                "iscrowd": 0,
            }
        )
        ann_id += 1

    coco = {
        "info": {
            "description": "Minimal COCO polygon fixture for mask-geometry import validation.",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    coco_path = annotation_dir / "instances_fixture.json"
    coco_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    report = {
        "output": str(output),
        "coco_json": str(coco_path),
        "image_root": str(image_dir),
        "images": len(images),
        "annotations": len(annotations),
        "purpose": "portable smoke-test fixture for validating COCO polygon to mask-derived measurement geometry conversion",
    }
    (output / "fixture_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tiny COCO polygon fixture for mask-geometry import tests.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(json.dumps(make_mask_geometry_fixture(args.output, overwrite=args.overwrite), indent=2))


if __name__ == "__main__":
    main()

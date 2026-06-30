from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def _distance(points: list[list[float]]) -> float:
    p1, p2 = np.asarray(points[0], dtype="float32"), np.asarray(points[1], dtype="float32")
    return float(np.linalg.norm(p1 - p2))


def train_measurement_calibration(dataset: str | Path, model_dir: str | Path) -> dict:
    dataset = Path(dataset)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    length_scales = []
    width_scales = []
    instance_count = 0
    for anno_path in sorted((dataset / "annotations").glob("*.json")):
        payload = read_json(anno_path)
        for inst in payload.get("instances", []):
            if not {"length_cm", "width_cm", "length_keypoints", "width_keypoints"}.issubset(inst):
                continue
            length_px = _distance(inst["length_keypoints"])
            width_px = _distance(inst["width_keypoints"])
            if length_px > 0:
                length_scales.append(float(inst["length_cm"]) * 10.0 / length_px)
            if width_px > 0:
                width_scales.append(float(inst["width_cm"]) * 10.0 / width_px)
            instance_count += 1
    if not length_scales or not width_scales:
        raise RuntimeError("No measurement calibration samples found. Need keypoints and cm labels.")
    calibration = {
        "model_type": "keypoint_linear_calibration",
        "dataset": str(dataset),
        "instances": instance_count,
        "length_mm_per_pixel": round(float(np.mean(length_scales)), 6),
        "width_mm_per_pixel": round(float(np.mean(width_scales)), 6),
        "length_scale_std": round(float(np.std(length_scales)), 6),
        "width_scale_std": round(float(np.std(width_scales)), 6),
    }
    write_json(model_dir / "measurement_calibration.json", calibration)
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    args = parser.parse_args()
    print(train_measurement_calibration(args.dataset, args.model_dir))


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import FISH_TRAIT_FIELDS
from .utils import read_json


@dataclass
class MeasuredFish:
    bbox_xyxy: list[int]
    length_cm: float
    width_cm: float
    camera_id: str
    frame_id: int
    instance_id: int
    geometry: dict[str, float]
    length_keypoints: list[list[float]] | None = None
    width_keypoints: list[list[float]] | None = None
    source_fish_id: str | None = None


class AnnotationMeasurementBackend:
    """Measurement backend for annotated images.

    In production this can be replaced by the underwater detection and
    measurement model. The interface stays the same.
    """

    def __init__(
        self,
        annotations_dir: str | Path,
        mm_per_pixel: float = 0.72,
        length_mm_per_pixel: float | None = None,
        width_mm_per_pixel: float | None = None,
        use_annotation_measurements: bool = True,
    ):
        self.annotations_dir = Path(annotations_dir)
        self.length_mm_per_pixel = float(length_mm_per_pixel if length_mm_per_pixel is not None else mm_per_pixel)
        self.width_mm_per_pixel = float(width_mm_per_pixel if width_mm_per_pixel is not None else mm_per_pixel)
        self.use_annotation_measurements = use_annotation_measurements

    def detect_and_measure(self, image_path: str | Path) -> list[MeasuredFish]:
        image_path = Path(image_path)
        anno_path = self.annotations_dir / f"{image_path.stem}.json"
        payload = read_json(anno_path)
        out: list[MeasuredFish] = []
        for inst in payload.get("instances", []):
            if self.use_annotation_measurements and "length_cm" in inst and "width_cm" in inst:
                length_cm = float(inst["length_cm"])
                width_cm = float(inst["width_cm"])
            else:
                length_cm, width_cm = self._measure_from_keypoints(inst)
            geometry = self._collect_geometry(inst, length_cm, width_cm)
            out.append(
                MeasuredFish(
                    bbox_xyxy=[int(v) for v in inst["bbox_xyxy"]],
                    length_cm=round(length_cm, 2),
                    width_cm=round(width_cm, 2),
                    camera_id=str(inst.get("camera_id", payload.get("camera_id", "c1"))),
                    frame_id=int(inst.get("frame_id", payload.get("frame_id", 0))),
                    instance_id=int(inst.get("instance_id", len(out))),
                    geometry=geometry,
                    length_keypoints=inst.get("length_keypoints"),
                    width_keypoints=inst.get("width_keypoints"),
                    source_fish_id=inst.get("fish_id"),
                )
            )
        return out

    def _measure_from_keypoints(self, inst: dict) -> tuple[float, float]:
        p1, p2 = inst["length_keypoints"]
        p3, p4 = inst["width_keypoints"]
        length_px = float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))
        width_px = float(np.linalg.norm(np.asarray(p3) - np.asarray(p4)))
        return length_px * self.length_mm_per_pixel / 10.0, width_px * self.width_mm_per_pixel / 10.0

    def _collect_geometry(self, inst: dict, length_cm: float, width_cm: float) -> dict[str, float]:
        raw = dict(inst.get("geometry") or inst.get("metrics") or {})
        if "total_length" in raw and "total_length_cm" not in raw:
            raw["total_length_cm"] = raw["total_length"]
        if "body_length" in raw and "body_length_cm" not in raw:
            raw["body_length_cm"] = raw["body_length"]
        if "body_height" in raw and "body_height_cm" not in raw:
            raw["body_height_cm"] = raw["body_height"]
        if "caudal_peduncle_length" in raw and "caudal_peduncle_length_cm" not in raw:
            raw["caudal_peduncle_length_cm"] = raw["caudal_peduncle_length"]
        if "caudal_peduncle_height" in raw and "caudal_peduncle_height_cm" not in raw:
            raw["caudal_peduncle_height_cm"] = raw["caudal_peduncle_height"]
        if "eye_diameter" in raw and "eye_diameter_cm" not in raw:
            raw["eye_diameter_cm"] = raw["eye_diameter"]

        raw.setdefault("total_length_cm", length_cm)
        raw.setdefault("body_length_cm", length_cm * 0.86)
        raw.setdefault("body_height_cm", width_cm)
        raw.setdefault("width_cm", width_cm)
        raw.setdefault("caudal_peduncle_length_cm", length_cm * 0.14)
        raw.setdefault("caudal_peduncle_height_cm", width_cm * 0.36)
        raw.setdefault("eye_diameter_cm", width_cm * 0.16)

        return {field: round(float(raw[field]), 2) for field in FISH_TRAIT_FIELDS if field in raw}

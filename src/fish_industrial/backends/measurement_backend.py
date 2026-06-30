from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol

from ..measurement import AnnotationMeasurementBackend, MeasuredFish
from ..utils import read_json


class MeasurementBackend(Protocol):
    def detect_and_measure(self, image_path: str | Path) -> list[MeasuredFish]:
        """Return fish detections, keypoint-based measurements, and geometry."""


class ExternalMeasurementJsonBackend(AnnotationMeasurementBackend):
    """Use detector/measurement JSON files as the production bridge.

    This adapter lets the original stereo/depth/keypoint measurement project
    write results into ``measurement_results/<image_stem>.json`` while the joint
    ReID pipeline reads the same interface as annotated datasets.
    """

    def __init__(self, results_dir: str | Path):
        super().__init__(results_dir, use_annotation_measurements=True)


class ProductionMeasurementBackend:
    """Dynamic adapter for a detector + keypoint + geometry model.

    The backend module must expose one of the following:

    - ``create_backend(config_path, checkpoint_path, device)`` returning an
      object with ``detect_and_measure(image_path)``.
    - ``detect_and_measure(image_path, config_path, checkpoint_path, device)``.

    Returned dictionaries are normalized into ``MeasuredFish``. Accepted keys:
    ``bbox_xyxy``, ``length_cm``, ``width_cm``, ``geometry``, ``camera_id``,
    ``frame_id``, ``instance_id``, and optional ``fish_id``.
    """

    def __init__(
        self,
        backend_module: str | Path,
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
    ):
        self.backend_module = Path(backend_module)
        self.config_path = Path(config_path) if config_path else None
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = device
        self.backend = self._load_backend()

    def _load_module(self):
        if not self.backend_module.exists():
            raise FileNotFoundError(
                f"Measurement backend module not found: {self.backend_module}. "
                "Provide a Python file exporting create_backend(...) or detect_and_measure(...)."
            )
        spec = importlib.util.spec_from_file_location("fish_measurement_runtime_backend", self.backend_module)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load backend module: {self.backend_module}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _load_backend(self):
        module = self._load_module()
        if hasattr(module, "create_backend"):
            return module.create_backend(
                config_path=str(self.config_path) if self.config_path else None,
                checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
                device=self.device,
            )
        if hasattr(module, "detect_and_measure"):
            return module
        raise AttributeError(
            f"{self.backend_module} must define create_backend(...) or detect_and_measure(...)."
        )

    def _raw_detect(self, image_path: Path):
        if hasattr(self.backend, "detect_and_measure"):
            try:
                return self.backend.detect_and_measure(image_path)
            except TypeError:
                return self.backend.detect_and_measure(
                    image_path,
                    config_path=str(self.config_path) if self.config_path else None,
                    checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
                    device=self.device,
                )
        raise AttributeError("Loaded backend has no detect_and_measure method.")

    def detect_and_measure(self, image_path: str | Path) -> list[MeasuredFish]:
        image_path = Path(image_path)
        raw = self._raw_detect(image_path)
        if isinstance(raw, dict):
            instances = raw.get("instances", [])
            default_camera = raw.get("camera_id", "c1")
            default_frame = raw.get("frame_id", 0)
        else:
            instances = raw
            default_camera = "c1"
            default_frame = 0
        out: list[MeasuredFish] = []
        for idx, inst in enumerate(instances):
            bbox = inst["bbox_xyxy"]
            geometry = dict(inst.get("geometry") or inst.get("metrics") or {})
            length_cm = float(inst.get("length_cm", geometry.get("total_length_cm", 0.0)))
            width_cm = float(inst.get("width_cm", geometry.get("width_cm", geometry.get("body_height_cm", 0.0))))
            out.append(
                MeasuredFish(
                    bbox_xyxy=[int(v) for v in bbox],
                    length_cm=round(length_cm, 2),
                    width_cm=round(width_cm, 2),
                    camera_id=str(inst.get("camera_id", default_camera)),
                    frame_id=int(inst.get("frame_id", default_frame)),
                    instance_id=int(inst.get("instance_id", idx)),
                    geometry={k: round(float(v), 2) for k, v in geometry.items()},
                    length_keypoints=inst.get("length_keypoints"),
                    width_keypoints=inst.get("width_keypoints"),
                    source_fish_id=inst.get("fish_id"),
                )
            )
        return out


def load_measurement_backend_from_bundle(bundle: str | Path) -> MeasurementBackend | None:
    """Create a production measurement backend if a bundle config requests one."""

    bundle = Path(bundle)
    config_path = bundle / "measurement_backend.json"
    if not config_path.exists():
        return None
    payload = read_json(config_path)
    kind = payload.get("kind")
    if kind == "external_json":
        return ExternalMeasurementJsonBackend(bundle / payload["results_dir"])
    if kind == "production_module":
        return ProductionMeasurementBackend(
            backend_module=bundle / payload["backend_module"],
            config_path=bundle / payload["config_path"] if payload.get("config_path") else None,
            checkpoint_path=bundle / payload["checkpoint_path"] if payload.get("checkpoint_path") else None,
            device=payload.get("device", "cuda"),
        )
    raise ValueError(f"Unsupported measurement backend kind: {kind}")

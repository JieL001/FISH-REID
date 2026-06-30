from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ..gallery import ReIDGallery
from ..utils import read_json


class ReIDBackend(Protocol):
    def query(self, crop_bgr: np.ndarray, topk: int = 5) -> tuple[str, float, list[dict]]:
        """Return predicted ID, score, and top-k candidates for one crop."""


class PrototypeGalleryBackend:
    """Self-contained baseline backend using the current prototype gallery."""

    def __init__(self, gallery: ReIDGallery):
        self.gallery = gallery

    @classmethod
    def load(cls, gallery_path: str | Path) -> "PrototypeGalleryBackend":
        return cls(ReIDGallery.load(gallery_path))

    def query(self, crop_bgr: np.ndarray, topk: int = 5) -> tuple[str, float, list[dict]]:
        return self.gallery.query(crop_bgr, topk=topk)


class CADLClipReIDBackend:
    """Adapter for a production CADL/CLIP-ReID feature extractor.

    The backend module is loaded dynamically so this standalone folder can be
    copied without vendoring the full FastReID codebase. The module must expose
    one of the following:

    - ``create_extractor(config_path, checkpoint_path, device)`` returning an
      object with ``extract(image_bgr) -> 1D np.ndarray``.
    - ``extract(image_bgr, config_path, checkpoint_path, device)``.

    Gallery JSON format:
    ``{"fish_ids": [...], "features": [[...]], "threshold": 0.55}``.
    """

    def __init__(
        self,
        gallery_path: str | Path,
        backend_module: str | Path,
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
    ):
        self.gallery_path = Path(gallery_path)
        self.backend_module = Path(backend_module)
        self.config_path = Path(config_path) if config_path else None
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = device
        self.fish_ids, self.features, self.threshold = self._load_gallery(self.gallery_path)
        self.extractor = self._load_extractor()

    @staticmethod
    def _load_gallery(path: Path) -> tuple[list[str], np.ndarray, float]:
        payload = read_json(path)
        features = np.asarray(payload["features"], dtype="float32")
        if features.ndim != 2:
            raise ValueError(f"Expected 2D gallery features in {path}")
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-6)
        return list(payload["fish_ids"]), features, float(payload.get("threshold", 0.5))

    def _load_module(self):
        if not self.backend_module.exists():
            raise FileNotFoundError(
                f"CADL/CLIP-ReID backend module not found: {self.backend_module}. "
                "Provide a Python file exporting create_extractor(...) or extract(...)."
            )
        spec = importlib.util.spec_from_file_location("cadl_clipreid_runtime_backend", self.backend_module)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load backend module: {self.backend_module}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _load_extractor(self):
        module = self._load_module()
        if hasattr(module, "create_extractor"):
            return module.create_extractor(
                config_path=str(self.config_path) if self.config_path else None,
                checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
                device=self.device,
            )
        if hasattr(module, "extract"):
            return module
        raise AttributeError(
            f"{self.backend_module} must define create_extractor(...) or extract(...)."
        )

    def _extract(self, crop_bgr: np.ndarray) -> np.ndarray:
        if hasattr(self.extractor, "extract"):
            try:
                feat = self.extractor.extract(crop_bgr)
            except TypeError:
                feat = self.extractor.extract(
                    crop_bgr,
                    config_path=str(self.config_path) if self.config_path else None,
                    checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
                    device=self.device,
                )
        else:
            feat = self.extractor.extract(
                crop_bgr,
                config_path=str(self.config_path) if self.config_path else None,
                checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
                device=self.device,
            )
        feat = np.asarray(feat, dtype="float32").reshape(-1)
        feat /= max(float(np.linalg.norm(feat)), 1e-6)
        return feat

    def query(self, crop_bgr: np.ndarray, topk: int = 5) -> tuple[str, float, list[dict]]:
        feat = self._extract(crop_bgr)
        if feat.shape[0] != self.features.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: extractor={feat.shape[0]}, gallery={self.features.shape[1]}"
            )
        scores = self.features @ feat
        order = np.argsort(-scores)[:topk]
        candidates = [
            {"fish_id": self.fish_ids[int(i)], "score": round(float(scores[int(i)]), 4)}
            for i in order
        ]
        best = candidates[0]
        pred = best["fish_id"] if float(best["score"]) >= self.threshold else "UNKNOWN"
        return pred, float(best["score"]), candidates


def build_cadl_gallery_from_folder(
    reference_root: str | Path,
    backend_module: str | Path,
    output: str | Path,
    config_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    threshold: float = 0.5,
    device: str = "cuda",
) -> dict:
    """Build a feature gallery with a CADL/CLIP-ReID extractor module."""

    reference_root = Path(reference_root)
    output = Path(output)
    temp_payload = {"fish_ids": ["__temp__"], "features": [[1.0]], "threshold": threshold}
    temp_gallery = output.with_suffix(".temp_gallery.json")
    from ..utils import write_json, list_images

    write_json(temp_gallery, temp_payload)
    backend = CADLClipReIDBackend(
        gallery_path=temp_gallery,
        backend_module=backend_module,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=device,
    )
    if temp_gallery.exists():
        temp_gallery.unlink()

    fish_ids: list[str] = []
    features: list[np.ndarray] = []
    for fish_dir in sorted(p for p in reference_root.iterdir() if p.is_dir()):
        feats = []
        for image_path in list_images(fish_dir):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            feats.append(backend._extract(image))
        if not feats:
            continue
        proto = np.mean(np.stack(feats, axis=0), axis=0)
        proto /= max(float(np.linalg.norm(proto)), 1e-6)
        fish_ids.append(fish_dir.name)
        features.append(proto)
    if not features:
        raise RuntimeError(f"No reference crops found under {reference_root}")

    payload = {
        "backend": "cadl_clipreid",
        "fish_ids": fish_ids,
        "features": np.stack(features, axis=0).tolist(),
        "threshold": threshold,
        "config_path": str(config_path) if config_path else None,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
    }
    from ..utils import write_json

    write_json(output, payload)
    return payload

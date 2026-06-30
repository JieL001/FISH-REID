from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .utils import list_images, read_json, write_json


def extract_feature(image_bgr: np.ndarray) -> np.ndarray:
    image = cv2.resize(image_bgr, (160, 80), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    parts = []
    for channel, bins, value_range in ((0, 48, [0, 180]), (1, 32, [0, 256]), (2, 32, [0, 256])):
        hist = cv2.calcHist([hsv], [channel], None, [bins], value_range).flatten().astype("float32")
        parts.append(hist)
    feat = np.concatenate(parts)
    feat /= max(float(feat.sum()), 1.0)
    feat /= max(float(np.linalg.norm(feat)), 1e-6)
    return feat


@dataclass
class Match:
    fish_id: str
    score: float


class ReIDGallery:
    def __init__(self, fish_ids: list[str], features: np.ndarray, threshold: float = 0.82):
        self.fish_ids = fish_ids
        self.features = features.astype("float32")
        self.threshold = threshold

    @classmethod
    def load(cls, path: str | Path) -> "ReIDGallery":
        payload = read_json(path)
        return cls(payload["fish_ids"], np.asarray(payload["features"], dtype="float32"), float(payload["threshold"]))

    def save(self, path: str | Path) -> None:
        write_json(
            path,
            {
                "fish_ids": self.fish_ids,
                "features": self.features.tolist(),
                "threshold": self.threshold,
            },
        )

    def query(self, crop_bgr: np.ndarray, topk: int = 5) -> tuple[str, float, list[dict]]:
        feat = extract_feature(crop_bgr)
        scores = self.features @ feat
        order = np.argsort(-scores)[:topk]
        top = [Match(self.fish_ids[i], float(scores[i])) for i in order]
        best = top[0]
        pred = best.fish_id if best.score >= self.threshold else "UNKNOWN"
        return pred, best.score, [{"fish_id": m.fish_id, "score": round(m.score, 4)} for m in top]


def build_gallery(reference_root: str | Path, threshold: float, output: str | Path) -> ReIDGallery:
    reference_root = Path(reference_root)
    fish_ids = []
    features = []
    for fish_dir in sorted(p for p in reference_root.iterdir() if p.is_dir()):
        crop_paths = list_images(fish_dir)
        if not crop_paths:
            continue
        feats = []
        for path in crop_paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            feats.append(extract_feature(image))
        if not feats:
            continue
        proto = np.mean(np.stack(feats, axis=0), axis=0)
        proto /= max(float(np.linalg.norm(proto)), 1e-6)
        fish_ids.append(fish_dir.name)
        features.append(proto)
    if not features:
        raise RuntimeError(f"No reference crops found under {reference_root}")
    gallery = ReIDGallery(fish_ids, np.stack(features, axis=0), threshold)
    gallery.save(output)
    return gallery


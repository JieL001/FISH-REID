from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .gallery import extract_feature as extract_hsv_feature


class FeatureEncoder(Protocol):
    name: str

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        ...


def _l2_normalize(feature: np.ndarray) -> np.ndarray:
    feature = feature.astype("float32").reshape(-1)
    norm = float(np.linalg.norm(feature))
    if norm < 1e-6:
        return feature
    return feature / norm


@dataclass
class HSVEncoder:
    name: str = "hsv"

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        return extract_hsv_feature(image_bgr)


@dataclass
class ColorTextureEncoder:
    name: str = "color_texture"

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        image = cv2.resize(image_bgr, (160, 80), interpolation=cv2.INTER_AREA)
        hsv_feat = extract_hsv_feature(image)

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab_parts = []
        for channel in range(3):
            hist = cv2.calcHist([lab], [channel], None, [32], [0, 256]).flatten().astype("float32")
            hist /= max(float(hist.sum()), 1.0)
            lab_parts.append(hist)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lbp = _uniform_lbp_hist(gray)
        grad = _gradient_hist(gray)
        moments = _color_moments(image)
        return _l2_normalize(np.concatenate([hsv_feat, *lab_parts, lbp, grad, moments]))


def _uniform_lbp_hist(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype("uint8")
    center = gray[1:-1, 1:-1]
    neighbors = [
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    ]
    code = np.zeros_like(center, dtype="uint8")
    for bit, neighbor in enumerate(neighbors):
        code |= ((neighbor >= center).astype("uint8") << bit)
    hist = cv2.calcHist([code], [0], None, [256], [0, 256]).flatten().astype("float32")
    hist /= max(float(hist.sum()), 1.0)
    return hist


def _gradient_hist(gray: np.ndarray, bins: int = 18) -> np.ndarray:
    gray_f = gray.astype("float32") / 255.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    angle = np.mod(angle, np.pi)
    hist, _ = np.histogram(angle.reshape(-1), bins=bins, range=(0, np.pi), weights=mag.reshape(-1))
    hist = hist.astype("float32")
    hist /= max(float(hist.sum()), 1e-6)
    return hist


def _color_moments(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype("float32")
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype("float32")
    values = []
    for image, scale in ((hsv, [180.0, 255.0, 255.0]), (lab, [255.0, 255.0, 255.0])):
        for channel in range(3):
            data = image[:, :, channel] / scale[channel]
            values.append(float(np.mean(data)))
            values.append(float(np.std(data)))
    return np.asarray(values, dtype="float32")


class DinoV2Encoder:
    name = "dinov2_vits14"

    def __init__(self, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        image = cv2.cvtColor(cv2.resize(image_bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0).to(self.device) / 255.0
        x = (x - self.mean) / self.std
        with torch.no_grad():
            feat = self.model(x)
        return _l2_normalize(feat.detach().cpu().numpy().reshape(-1))


def build_encoder(name: str) -> FeatureEncoder:
    normalized = name.strip().lower()
    fish_ssl_prefixes = ("fish_ssl:", "fish_ssl=")
    if normalized == "hsv":
        return HSVEncoder()
    if normalized in {"color_texture", "texture", "fish_texture"}:
        return ColorTextureEncoder()
    if normalized in {"dinov2", "dinov2_vits14"}:
        return DinoV2Encoder()
    if normalized == "fish_ssl" or normalized.startswith(fish_ssl_prefixes):
        from .fish_ssl_encoder import FishSSLEncoder

        checkpoint = None
        for prefix in fish_ssl_prefixes:
            if normalized.startswith(prefix):
                checkpoint = name.split(prefix, 1)[1].strip()
                break
        checkpoint = checkpoint or os.environ.get("FISH_SSL_ENCODER_CHECKPOINT")
        checkpoint = checkpoint or str(Path("models") / "fish_ssl_encoder" / "fish_ssl_encoder.pt")
        if not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"Fish SSL checkpoint not found: {checkpoint}. "
                "Train it with scripts/63_train_fish_ssl_encoder.py or pass --encoder fish_ssl:path/to/checkpoint.pt"
            )
        return FishSSLEncoder(checkpoint=checkpoint)
    raise ValueError(f"Unknown encoder: {name}")

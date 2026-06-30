from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_IMAGE_SIZE = (128, 256)  # height, width


def image_to_tensor(image_bgr: np.ndarray, image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE):
    import torch

    height, width = image_size
    image = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image).float().permute(2, 0, 1) / 255.0


def l2_normalize(feature: np.ndarray) -> np.ndarray:
    feature = feature.astype("float32").reshape(-1)
    norm = float(np.linalg.norm(feature))
    return feature / max(norm, 1e-6)


def random_patch_mask(
    batch_size: int,
    height: int,
    width: int,
    patch_size: int,
    mask_ratio: float,
    device,
):
    import torch

    grid_h = max(height // patch_size, 1)
    grid_w = max(width // patch_size, 1)
    patch_count = grid_h * grid_w
    masked_count = max(1, int(round(patch_count * mask_ratio)))
    masks = torch.zeros((batch_size, 1, grid_h, grid_w), dtype=torch.float32, device=device)
    for row in range(batch_size):
        perm = torch.randperm(patch_count, device=device)[:masked_count]
        masks[row, 0].view(-1)[perm] = 1.0
    return torch.nn.functional.interpolate(masks, size=(height, width), mode="nearest")


def apply_mask(x, mask, fill_value: float = 0.5):
    return x * (1.0 - mask) + fill_value * mask


def masked_reconstruction_loss(recon, target, mask):
    import torch

    weighted = (recon - target) ** 2 * mask
    denom = torch.clamp(mask.sum() * target.shape[1], min=1.0)
    return weighted.sum() / denom


def build_tiny_fish_mae(feature_dim: int = 128):
    import torch
    from torch import nn

    class TinyFishMAE(nn.Module):
        def __init__(self, feature_dim: int = 128):
            super().__init__()
            self.feature_dim = int(feature_dim)
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, self.feature_dim, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(self.feature_dim),
                nn.ReLU(inplace=True),
            )
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(self.feature_dim, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
                nn.Sigmoid(),
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            zmap = self.encoder(x)
            feature = self.pool(zmap).flatten(1)
            recon = self.decoder(zmap)
            return recon, feature

        def encode(self, x):
            zmap = self.encoder(x)
            return self.pool(zmap).flatten(1)

    return TinyFishMAE(feature_dim=feature_dim)


@dataclass
class FishSSLEncoder:
    checkpoint: str | Path
    device: str | None = None
    name: str = "fish_ssl"

    def __post_init__(self) -> None:
        import torch

        self.torch = torch
        self.checkpoint = Path(self.checkpoint)
        payload = torch.load(self.checkpoint, map_location="cpu")
        config = payload.get("config", {})
        self.image_size = tuple(config.get("image_size", DEFAULT_IMAGE_SIZE))
        self.feature_dim = int(config.get("feature_dim", 128))
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_tiny_fish_mae(feature_dim=self.feature_dim)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval().to(self.device)

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = image_to_tensor(image_bgr, self.image_size).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feature = self.model.encode(x)
        return l2_normalize(feature.detach().cpu().numpy().reshape(-1))


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    import torch

    payload = torch.load(Path(path), map_location="cpu")
    config = payload.get("config", {})
    return {
        "checkpoint": str(path),
        "feature_dim": config.get("feature_dim"),
        "image_size": config.get("image_size"),
        "epochs": payload.get("epochs"),
        "samples": payload.get("samples"),
        "final_loss": payload.get("final_loss"),
    }

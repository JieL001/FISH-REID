from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def _candidate_fastreid_roots() -> list[Path]:
    here = Path(__file__).resolve()
    candidates = []
    env_root = os.environ.get("FASTREID_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    for parent in here.parents:
        candidates.extend(
            [
                parent,
                parent / "vendor" / "fast-reid",
                parent.parent if parent.name == "industrial_fish_measurement_reid" else parent,
            ]
        )
    return candidates


def _ensure_fastreid_on_path() -> Path:
    for root in _candidate_fastreid_roots():
        if (root / "fastreid").is_dir() and (root / "tools" / "train_net.py").exists():
            root = root.resolve()
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return root
    raise RuntimeError(
        "Cannot find FastReID root. Set FASTREID_ROOT to the folder containing "
        "fastreid/ and tools/train_net.py, or copy this project next to fast-reid-master."
    )


class CADLClipReIDExtractor:
    """Runtime feature extractor for trained CADL/CLIP-ReID checkpoints."""

    def __init__(
        self,
        config_path: str | None,
        checkpoint_path: str | None,
        device: str = "cuda",
    ):
        if config_path is None:
            raise ValueError("config_path is required for CADL/CLIP-ReID runtime.")
        if checkpoint_path is None:
            raise ValueError("checkpoint_path is required for CADL/CLIP-ReID runtime.")
        self.fastreid_root = _ensure_fastreid_on_path()

        from fastreid.config import get_cfg
        from fastreid.data.transforms import build_transforms
        from fastreid.engine import DefaultPredictor

        self.cfg = get_cfg()
        self.cfg.merge_from_file(str(config_path))
        self.cfg.defrost()
        self.cfg.MODEL.WEIGHTS = str(checkpoint_path)
        self.cfg.MODEL.DEVICE = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        self.cfg.MODEL.BACKBONE.PRETRAIN = False
        self.cfg.freeze()

        self.transform = build_transforms(self.cfg, is_train=False)
        self.predictor = DefaultPredictor(self.cfg)

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image passed to CADL/CLIP-ReID extractor.")
        # FastReID transforms in this environment expect PIL RGB images.
        if image_bgr.dtype != np.uint8:
            image_bgr = np.clip(image_bgr, 0, 255).astype("uint8")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(Image.fromarray(image_rgb))
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        feat = self.predictor(tensor)
        if isinstance(feat, (tuple, list)):
            feat = feat[0]
        feat_np = feat.detach().cpu().numpy().reshape(-1).astype("float32")
        feat_np /= max(float(np.linalg.norm(feat_np)), 1e-6)
        return feat_np


def create_extractor(config_path: str | None, checkpoint_path: str | None, device: str = "cuda"):
    return CADLClipReIDExtractor(config_path=config_path, checkpoint_path=checkpoint_path, device=device)

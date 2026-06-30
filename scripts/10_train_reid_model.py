from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.gallery import build_gallery
from fish_industrial.utils import list_images, write_json


def train_reid_model(dataset: str | Path, model_dir: str | Path, threshold: float = 0.82) -> dict:
    dataset = Path(dataset)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reference_root = dataset / "reference_crops"
    gallery_path = model_dir / "reid_gallery.json"
    gallery = build_gallery(reference_root, threshold=threshold, output=gallery_path)
    samples = {
        fish_dir.name: len(list_images(fish_dir))
        for fish_dir in sorted(reference_root.iterdir())
        if fish_dir.is_dir()
    }
    report = {
        "model_type": "prototype_reid_gallery",
        "dataset": str(dataset),
        "gallery": str(gallery_path),
        "threshold": threshold,
        "identities": gallery.fish_ids,
        "samples_per_identity": samples,
    }
    write_json(model_dir / "reid_train_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    parser.add_argument("--threshold", type=float, default=0.82)
    args = parser.parse_args()
    print(train_reid_model(args.dataset, args.model_dir, args.threshold))


if __name__ == "__main__":
    main()

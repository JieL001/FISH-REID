from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.gallery import build_gallery


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/demo_run/gallery.json"))
    parser.add_argument("--threshold", type=float, default=0.82)
    args = parser.parse_args()
    gallery = build_gallery(Path(args.dataset) / "reference_crops", args.threshold, args.output)
    print(f"Gallery built: {args.output}")
    print(f"Known IDs: {gallery.fish_ids}")


if __name__ == "__main__":
    main()


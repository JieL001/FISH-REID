from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.continual import EnrollmentManager
from fish_industrial.gallery import build_gallery


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "outputs/demo_run"))
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--new-id", default="F004")
    parser.add_argument("--gallery-output", default=str(ROOT / "outputs/demo_run/gallery_after_enrollment.json"))
    parser.add_argument("--threshold", type=float, default=0.82)
    args = parser.parse_args()
    reference_root = Path(args.dataset) / "reference_crops"
    manager = EnrollmentManager(args.run)
    enrollment = manager.enroll(args.new_id, reference_root)
    gallery = build_gallery(reference_root, args.threshold, args.gallery_output)
    print({"enrollment": enrollment, "gallery_ids": gallery.fish_ids, "gallery": args.gallery_output})


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.gallery import build_gallery
from fish_industrial.utils import list_images, read_json, write_json


def apply_continual_job(
    job_path: str | Path,
    model_dir: str | Path,
    threshold: float = 0.82,
    gallery_name: str = "reid_gallery.json",
) -> dict:
    job_path = Path(job_path)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    job = read_json(job_path)
    reference_root = Path(job["reference_root"])
    if not reference_root.exists():
        raise FileNotFoundError(f"Reference root from continual job not found: {reference_root}")

    gallery_path = model_dir / gallery_name
    gallery = build_gallery(reference_root, threshold=threshold, output=gallery_path)
    samples = {
        fish_dir.name: len(list_images(fish_dir))
        for fish_dir in sorted(reference_root.iterdir())
        if fish_dir.is_dir()
    }
    report = {
        "job": str(job_path),
        "reference_root": str(reference_root),
        "model_dir": str(model_dir),
        "gallery": str(gallery_path),
        "threshold": threshold,
        "identities": gallery.fish_ids,
        "samples_per_identity": samples,
        "new_identities_from_job": sorted(job.get("new_identities", {}).keys()),
        "recommended_next_step": "Run scripts/train_cadl_clipreid.ps1 when enough reviewed samples are accumulated.",
    }
    write_json(model_dir / "continual_update_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    parser.add_argument("--threshold", type=float, default=0.82)
    parser.add_argument("--gallery-name", default="reid_gallery.json")
    args = parser.parse_args()
    print(apply_continual_job(args.job, args.model_dir, args.threshold, args.gallery_name))


if __name__ == "__main__":
    main()

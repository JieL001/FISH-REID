from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.active_sampling import build_active_sampling_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a confusion-driven active sampling plan.")
    parser.add_argument("--gallery", default=str(ROOT / "deploy_bundle/reid_gallery.json"))
    parser.add_argument(
        "--profiles",
        default=str(ROOT / "outputs/identity_profiles_after_continual/identity_profiles.json"),
    )
    parser.add_argument(
        "--results-dir",
        default=str(ROOT / "outputs/bayesian_identity_decisions/results"),
    )
    parser.add_argument(
        "--tracklet-csv",
        default=str(ROOT / "outputs/tracklet_identity_posteriors/tracklet_identity_posteriors.csv"),
    )
    parser.add_argument("--output", default=str(ROOT / "outputs/active_sampling_plan"))
    parser.add_argument("--max-pairs", type=int, default=12)
    args = parser.parse_args()
    report = build_active_sampling_plan(
        gallery=args.gallery,
        profiles=args.profiles,
        results_dir=args.results_dir,
        tracklet_csv=args.tracklet_csv,
        output=args.output,
        max_pairs=args.max_pairs,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

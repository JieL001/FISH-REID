from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.identity_memory import build_identity_memory


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a persistent fish identity memory from observations and review/update events.")
    parser.add_argument(
        "--observations",
        default=str(ROOT / "outputs/identity_observations_after_continual/identity_measurement_observations.csv"),
    )
    parser.add_argument(
        "--profiles",
        default=str(ROOT / "outputs/identity_profiles_after_continual/identity_profiles.json"),
    )
    parser.add_argument(
        "--review-decisions",
        default=str(ROOT / "outputs/identity_profiles/review_decisions_demo.csv"),
    )
    parser.add_argument("--update-report", default=str(ROOT / "models/continual_update_report.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/identity_memory"))
    args = parser.parse_args()
    memory = build_identity_memory(
        observations_csv=args.observations,
        output_dir=args.output,
        profiles_json=args.profiles,
        review_decisions_csv=args.review_decisions,
        update_report_json=args.update_report,
    )
    print(json.dumps(memory["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

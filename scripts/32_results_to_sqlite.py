from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.database import ingest_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/deploy_inference/results"))
    parser.add_argument("--db", default=str(ROOT / "outputs/fish_observations.sqlite"))
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    print(ingest_results(args.results, args.db, reset=not args.append))


if __name__ == "__main__":
    main()

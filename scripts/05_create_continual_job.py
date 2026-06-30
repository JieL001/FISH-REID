from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.continual import EnrollmentManager


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "outputs/demo_run"))
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    args = parser.parse_args()
    manager = EnrollmentManager(args.run)
    job = manager.create_continual_job(Path(args.dataset) / "reference_crops")
    print(f"Continual-learning job created: {job}")


if __name__ == "__main__":
    main()


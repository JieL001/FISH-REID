from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.demo_data import make_demo_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    path = make_demo_dataset(args.output, frames=args.frames)
    print(f"Demo dataset created: {path}")


if __name__ == "__main__":
    main()

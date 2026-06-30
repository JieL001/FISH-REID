from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.pipeline import JointPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--gallery", default=str(ROOT / "outputs/demo_run/gallery.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/demo_run"))
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()
    summary = JointPipeline(args.dataset, args.gallery, args.output, topk=args.topk).run()
    print(summary)


if __name__ == "__main__":
    main()


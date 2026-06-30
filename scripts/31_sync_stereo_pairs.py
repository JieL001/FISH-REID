from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import list_images, write_json


def _frame_key(path: Path) -> str:
    numbers = re.findall(r"\d+", path.stem)
    return numbers[-1] if numbers else path.stem


def sync_pairs(left_dir: str | Path, right_dir: str | Path, output: str | Path) -> dict:
    left_dir = Path(left_dir)
    right_dir = Path(right_dir)
    left = list_images(left_dir)
    right = list_images(right_dir)
    right_by_key = {_frame_key(p): p for p in right}
    pairs = []
    used_right = set()
    for left_path in left:
        key = _frame_key(left_path)
        right_path = right_by_key.get(key)
        if right_path is None:
            continue
        used_right.add(right_path)
        pairs.append(
            {
                "pair_id": f"pair_{len(pairs):06d}",
                "frame_key": key,
                "left_image": str(left_path),
                "right_image": str(right_path),
            }
        )
    report = {
        "left_dir": str(left_dir),
        "right_dir": str(right_dir),
        "left_images": len(left),
        "right_images": len(right),
        "pairs": len(pairs),
        "unmatched_left": len(left) - len(pairs),
        "unmatched_right": len(right) - len(used_right),
        "pair_list": pairs,
    }
    write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left-dir", required=True)
    parser.add_argument("--right-dir", required=True)
    parser.add_argument("--output", default=str(ROOT / "outputs/stereo_pairs.json"))
    args = parser.parse_args()
    print(sync_pairs(args.left_dir, args.right_dir, args.output))


if __name__ == "__main__":
    main()

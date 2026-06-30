from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.texture_identity_field import build_texture_identity_field


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anatomy-canonicalized per-fish texture identity fields.")
    parser.add_argument("--dataset", default=str(ROOT / "outputs/canonicalization_open_set_eval/canonical_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/texture_identity_field/model"))
    parser.add_argument("--known-id", action="append", default=[])
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--min-std", type=float, default=0.035)
    parser.add_argument("--max-reference-per-id", type=int, default=30)
    args = parser.parse_args()
    report = build_texture_identity_field(
        dataset=args.dataset,
        output=args.output,
        known_ids=args.known_id or None,
        field_size=(args.height, args.width),
        min_std=args.min_std,
        max_reference_per_id=args.max_reference_per_id,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

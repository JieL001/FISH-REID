from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.canonicalization import export_canonical_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/canonical_dataset"))
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--max-reference-per-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists. Use --overwrite to replace: {output}")
        shutil.rmtree(output)
    max_ref = args.max_reference_per_id if args.max_reference_per_id > 0 else None
    report = export_canonical_dataset(
        dataset=args.dataset,
        output=output,
        output_size=(args.width, args.height),
        max_reference_per_id=max_ref,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

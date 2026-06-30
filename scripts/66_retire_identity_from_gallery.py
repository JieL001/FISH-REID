from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def retire_identity_from_gallery(
    gallery: str | Path,
    output: str | Path,
    retire_ids: list[str],
) -> dict[str, Any]:
    gallery = Path(gallery)
    output = Path(output)
    payload = read_json(gallery)
    fish_ids = list(payload.get("fish_ids") or [])
    features = list(payload.get("features") or [])
    if len(fish_ids) != len(features):
        raise ValueError(f"Gallery fish_ids/features length mismatch in {gallery}")
    retire_set = set(retire_ids)
    missing = sorted(retire_set.difference(fish_ids))
    if missing:
        raise ValueError(f"Cannot retire IDs not present in gallery: {missing}")

    keep_indices = [idx for idx, fish_id in enumerate(fish_ids) if fish_id not in retire_set]
    retired_indices = [idx for idx, fish_id in enumerate(fish_ids) if fish_id in retire_set]
    if not keep_indices:
        raise ValueError("Retirement would leave an empty active gallery.")

    updated = dict(payload)
    updated["fish_ids"] = [fish_ids[idx] for idx in keep_indices]
    updated["features"] = [features[idx] for idx in keep_indices]
    updated["retirement_registry"] = {
        "source_gallery": str(gallery),
        "active_ids": updated["fish_ids"],
        "retired_ids": [fish_ids[idx] for idx in retired_indices],
        "policy": "retired identities are removed from automatic acceptance and must be routed to review or re-enrollment",
    }
    write_json(output, updated)

    report = {
        "source_gallery": str(gallery),
        "output_gallery": str(output),
        "input_id_count": len(fish_ids),
        "active_id_count": len(updated["fish_ids"]),
        "retired_id_count": len(retired_indices),
        "active_ids": updated["fish_ids"],
        "retired_ids": updated["retirement_registry"]["retired_ids"],
    }
    write_json(output.with_suffix(".retirement_report.json"), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--retire-id", action="append", required=True)
    args = parser.parse_args()
    report = retire_identity_from_gallery(args.gallery, args.output, args.retire_id)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import write_json


FIELDNAMES = [
    "observation_id",
    "crop",
    "image",
    "frame_id",
    "camera_id",
    "instance_id",
    "reid_score",
    "topk_json",
    "suggested_source_fish_id_demo_only",
    "decision",
    "new_id",
    "notes",
]


def _read_csv(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def create_review_decisions_template(
    unknown_queue: str | Path,
    output: str | Path,
    demo_autofill_source_id: bool = False,
) -> dict[str, Any]:
    rows = _read_csv(unknown_queue)
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        source_id = str(row.get("source_fish_id", "")).strip()
        decision = ""
        new_id = ""
        notes = ""
        if demo_autofill_source_id and source_id:
            decision = "enroll_new"
            new_id = source_id
            notes = "Demo autofill from hidden annotation; do not use for real deployment."
        out_rows.append(
            {
                "observation_id": row.get("observation_id", ""),
                "crop": row.get("crop", ""),
                "image": row.get("image", ""),
                "frame_id": row.get("frame_id", ""),
                "camera_id": row.get("camera_id", ""),
                "instance_id": row.get("instance_id", ""),
                "reid_score": row.get("reid_score", ""),
                "topk_json": row.get("topk_json", ""),
                "suggested_source_fish_id_demo_only": source_id,
                "decision": decision,
                "new_id": new_id,
                "notes": notes,
            }
        )

    output = Path(output)
    _write_csv(output, out_rows)
    summary = {
        "unknown_queue": str(unknown_queue),
        "output": str(output),
        "rows": len(out_rows),
        "autofilled_rows": sum(1 for row in out_rows if row.get("new_id")),
        "allowed_decisions": ["enroll_new", "merge_existing", "discard", "defer"],
        "required_for_enroll_new": ["decision=enroll_new", "new_id"],
    }
    write_json(output.with_suffix(".summary.json"), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a manual review decision CSV from unknown-fish queue.")
    parser.add_argument(
        "--unknown-queue",
        default=str(ROOT / "outputs/identity_profiles/unknown_enrollment_queue.csv"),
    )
    parser.add_argument("--output", default=str(ROOT / "outputs/identity_profiles/review_decisions_template.csv"))
    parser.add_argument("--demo-autofill-source-id", action="store_true")
    args = parser.parse_args()
    summary = create_review_decisions_template(
        unknown_queue=args.unknown_queue,
        output=args.output,
        demo_autofill_source_id=args.demo_autofill_source_id,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

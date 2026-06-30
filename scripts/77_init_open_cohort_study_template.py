from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


README = """# Open-cohort longitudinal fish identity dataset

This template is for the upgraded task: open-cohort, long-term fish identity
maintenance with measurement fusion and risk-controlled decisions.

It is stricter than a closed-set crop ReID dataset. A complete study should
include:

- per-frame or per-image detection/measurement annotations;
- stable fish IDs for enrolled known fish;
- explicit unknown/new-fish and retired-fish events;
- capture sessions with dates, tanks, cameras, and videos;
- tracklet IDs so crop-level decisions can be evaluated at video level;
- morphometric traits for identity-growth fusion.

Required directories:

```text
images/
annotations/
reference_crops/
metadata/
```

Required metadata files:

```text
metadata/capture_sessions.csv
metadata/cohort_events.csv
metadata/open_cohort_protocol.json
```

Annotation JSON files should include `session_id`, `timestamp`, `camera_id`,
`frame_id`, and an `instances` list. Each instance should include:

- `instance_id`
- `tracklet_id`
- `fish_id`, or `null` for unconfirmed/unknown fish
- `identity_state`: one of `active`, `new_candidate`, `retired`, `unknown`
- `bbox_xyxy`
- `length_keypoints`
- `width_keypoints`
- `geometry`

Use:

```powershell
python scripts/78_validate_open_cohort_study.py --dataset <dataset>
```

The validator separates demo readiness from real longitudinal readiness. Do not
claim long-term open-cohort validation until it reports the corresponding
protocol gates as passed.
"""


EXAMPLE_ANNOTATION: dict[str, Any] = {
    "image": "S001_c1_frame_000001.jpg",
    "session_id": "S001",
    "timestamp": "2026-01-01T09:00:00",
    "tank_id": "T01",
    "camera_id": "c1",
    "frame_id": 1,
    "instances": [
        {
            "instance_id": 0,
            "tracklet_id": "S001_c1_T0001",
            "fish_id": "F001",
            "identity_state": "active",
            "bbox_xyxy": [120, 80, 460, 210],
            "length_keypoints": [[130, 145], [450, 145]],
            "width_keypoints": [[290, 100], [290, 195]],
            "geometry": {
                "total_length_cm": 20.1,
                "body_length_cm": 17.3,
                "body_height_cm": 8.2,
                "caudal_peduncle_length_cm": 2.8,
                "caudal_peduncle_height_cm": 3.0,
                "eye_diameter_cm": 1.3,
                "width_cm": 8.2,
            },
        }
    ],
}


PROTOCOL: dict[str, Any] = {
    "name": "open_cohort_longitudinal_identity_protocol",
    "scope": "known-cohort maintenance plus new/retired identity events",
    "target_minimums": {
        "known_identities": 50,
        "instances": 1000,
        "sessions": 10,
        "cameras": 2,
        "tracklets": 50,
        "months": 1.0,
        "geometry_fraction": 0.8,
        "new_or_unknown_events": 1,
        "retirement_events": 1,
    },
    "recommended_targets_for_strong_paper": {
        "known_identities": 200,
        "instances": 50000,
        "sessions": 60,
        "cameras": 3,
        "tracklets": 1000,
        "months": 3.0,
        "tanks": 2,
    },
    "identity_states": ["active", "new_candidate", "retired", "unknown"],
    "event_types": [
        "enrollment",
        "active_observation",
        "new_candidate",
        "review_confirmed_new",
        "retirement",
        "re_entry",
    ],
    "evaluation_protocols": [
        "closed_cohort_reference",
        "open_set_unseen_identity",
        "open_cohort_new_and_retired_events",
        "longitudinal_growth_drift",
        "camera_or_tank_shift",
        "tracklet_identity_maintenance",
    ],
}


SESSION_ROWS = [
    {
        "session_id": "S001",
        "date": "2026-01-01",
        "start_time": "09:00:00",
        "end_time": "09:30:00",
        "tank_id": "T01",
        "camera_id": "c1",
        "video_file": "videos/T01_c1_S001.mp4",
        "notes": "first enrollment session",
    },
    {
        "session_id": "S002",
        "date": "2026-01-01",
        "start_time": "09:00:00",
        "end_time": "09:30:00",
        "tank_id": "T01",
        "camera_id": "c2",
        "video_file": "videos/T01_c2_S002.mp4",
        "notes": "synchronized second camera",
    },
    {
        "session_id": "S090",
        "date": "2026-04-01",
        "start_time": "09:00:00",
        "end_time": "09:30:00",
        "tank_id": "T01",
        "camera_id": "c1",
        "video_file": "videos/T01_c1_S090.mp4",
        "notes": "longitudinal follow-up session",
    },
]


EVENT_ROWS = [
    {
        "event_id": "E001",
        "fish_id": "F001",
        "event_type": "enrollment",
        "effective_session_id": "S001",
        "effective_date": "2026-01-01",
        "source": "manual_or_PIT_ground_truth",
        "notes": "identity enters the visual registry",
    },
    {
        "event_id": "E002",
        "fish_id": "UNKNOWN_001",
        "event_type": "new_candidate",
        "effective_session_id": "S045",
        "effective_date": "2026-02-15",
        "source": "vision_system_review_queue",
        "notes": "candidate new fish requiring review",
    },
    {
        "event_id": "E003",
        "fish_id": "F001",
        "event_type": "retirement",
        "effective_session_id": "S090",
        "effective_date": "2026-04-01",
        "source": "cohort_management_record",
        "notes": "identity should no longer be auto-accepted as active",
    },
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def init_template(dataset: str | Path, overwrite: bool = False) -> dict[str, Any]:
    dataset = Path(dataset)
    dirs = [
        dataset / "images",
        dataset / "annotations",
        dataset / "reference_crops" / "F001",
        dataset / "metadata",
        dataset / "videos",
    ]
    for path in dirs:
        path.mkdir(parents=True, exist_ok=True)

    files = {
        dataset / "README_OPEN_COHORT_DATASET.md": README,
        dataset / "annotations" / "S001_c1_frame_000001.example.json": json.dumps(
            EXAMPLE_ANNOTATION, indent=2, ensure_ascii=False
        ),
        dataset / "metadata" / "open_cohort_protocol.json": json.dumps(
            PROTOCOL, indent=2, ensure_ascii=False
        ),
    }
    for path, text in files.items():
        if overwrite or not path.exists():
            path.write_text(text, encoding="utf-8")

    session_path = dataset / "metadata" / "capture_sessions.csv"
    if overwrite or not session_path.exists():
        write_csv(session_path, SESSION_ROWS)

    events_path = dataset / "metadata" / "cohort_events.csv"
    if overwrite or not events_path.exists():
        write_csv(events_path, EVENT_ROWS)

    return {
        "dataset": str(dataset),
        "created_dirs": [str(p) for p in dirs],
        "metadata": {
            "capture_sessions": str(session_path),
            "cohort_events": str(events_path),
            "protocol": str(dataset / "metadata" / "open_cohort_protocol.json"),
        },
        "next_step": f"python scripts/78_validate_open_cohort_study.py --dataset {dataset}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(json.dumps(init_template(args.dataset, args.overwrite), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

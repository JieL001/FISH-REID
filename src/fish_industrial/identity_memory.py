from __future__ import annotations

import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .geometry import FISH_TRAIT_FIELDS
from .utils import read_json, write_json


def _read_csv(path: str | Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_json_optional(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    return read_json(path)


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    numeric = _float(value)
    if numeric is None:
        return None
    return int(numeric)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 4)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(statistics.median(values)), 4)


def _stdev(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return round(float(statistics.stdev(values)), 4)


def _trait_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [_float(row.get(field)) for row in rows]
    values = [v for v in values if v is not None]
    latest = None
    rows_with_frame = sorted(
        ((row, _int(row.get("frame_id"))) for row in rows if _float(row.get(field)) is not None),
        key=lambda item: -1 if item[1] is None else item[1],
    )
    if rows_with_frame:
        latest = _float(rows_with_frame[-1][0].get(field))
    return {
        "mean": _mean(values),
        "median": _median(values),
        "std": _stdev(values),
        "min": round(min(values), 4) if values else None,
        "max": round(max(values), 4) if values else None,
        "latest": latest,
        "n": len(values),
    }


def _frame_range(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frames = [_int(row.get("frame_id")) for row in rows]
    frames = [v for v in frames if v is not None]
    if not frames:
        return {"first_frame": None, "last_frame": None, "frame_span": None}
    return {"first_frame": min(frames), "last_frame": max(frames), "frame_span": max(frames) - min(frames)}


def _observation_tail(rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    def frame_key(row: dict[str, Any]) -> int:
        frame = _int(row.get("frame_id"))
        return -1 if frame is None else frame

    selected = sorted(rows, key=frame_key)[-limit:]
    out = []
    for row in selected:
        out.append(
            {
                "observation_id": row.get("observation_id", ""),
                "frame_id": row.get("frame_id", ""),
                "camera_id": row.get("camera_id", ""),
                "crop": row.get("crop", ""),
                "reid_score": _float(row.get("reid_score")),
                "total_length_cm": _float(row.get("total_length_cm")),
                "body_height_cm": _float(row.get("body_height_cm")),
            }
        )
    return out


def _time_series(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def frame_key(row: dict[str, Any]) -> int:
        frame = _int(row.get("frame_id"))
        return -1 if frame is None else frame

    out: list[dict[str, Any]] = []
    for row in sorted(rows, key=frame_key):
        item: dict[str, Any] = {
            "observation_id": row.get("observation_id", ""),
            "frame_id": _int(row.get("frame_id")),
            "camera_id": row.get("camera_id", ""),
            "crop": row.get("crop", ""),
            "reid_score": _float(row.get("reid_score")),
        }
        for field in FISH_TRAIT_FIELDS:
            item[field] = _float(row.get(field))
        out.append(item)
    return out


def _profiles_by_id(profile_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profiles = profile_payload.get("profiles", [])
    if isinstance(profiles, dict):
        return {str(k): v for k, v in profiles.items()}
    return {str(item.get("reid_id")): item for item in profiles if item.get("reid_id")}


def _review_events(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events = []
    for row in rows:
        decision = str(row.get("decision", "")).strip()
        if not decision:
            continue
        events.append(
            {
                "type": "manual_review_decision",
                "observation_id": row.get("observation_id", ""),
                "decision": decision,
                "new_id": row.get("new_id", ""),
                "crop": row.get("crop", ""),
                "notes": row.get("notes", ""),
            }
        )
    return events


def build_identity_memory(
    observations_csv: str | Path,
    output_dir: str | Path,
    profiles_json: str | Path | None = None,
    review_decisions_csv: str | Path | None = None,
    update_report_json: str | Path | None = None,
) -> dict[str, Any]:
    rows = _read_csv(observations_csv)
    profile_payload = _read_json_optional(profiles_json)
    review_rows = _read_csv(review_decisions_csv)
    update_report = _read_json_optional(update_report_json)
    profile_map = _profiles_by_id(profile_payload)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unknown_rows: list[dict[str, Any]] = []
    for row in rows:
        reid_id = str(row.get("reid_id", "")).strip() or "UNKNOWN"
        if reid_id.upper() == "UNKNOWN":
            unknown_rows.append(row)
        else:
            grouped[reid_id].append(row)

    samples_per_identity = update_report.get("samples_per_identity", {})
    new_ids_from_job = set(update_report.get("new_identities_from_job", []))

    identities: dict[str, Any] = {}
    for reid_id, identity_rows in sorted(grouped.items()):
        scores = [_float(row.get("reid_score")) for row in identity_rows]
        scores = [v for v in scores if v is not None]
        quality = [_float(row.get("measurement_quality")) for row in identity_rows]
        quality = [v for v in quality if v is not None]
        cameras = sorted({str(row.get("camera_id", "")) for row in identity_rows if row.get("camera_id")})
        profile = profile_map.get(reid_id, {})
        traits = {field: _trait_summary(identity_rows, field) for field in FISH_TRAIT_FIELDS}
        identities[reid_id] = {
            "status": "active",
            "is_new_identity_from_latest_update": reid_id in new_ids_from_job,
            "observations": len(identity_rows),
            "cameras": cameras,
            "frame_range": _frame_range(identity_rows),
            "avg_reid_score": _mean(scores),
            "min_reid_score": round(min(scores), 4) if scores else None,
            "avg_measurement_quality": _mean(quality),
            "full_geometry_observations": sum(
                str(row.get("has_full_geometry", "")).lower() == "true" for row in identity_rows
            ),
            "gallery_samples": samples_per_identity.get(reid_id),
            "example_crops": profile.get("example_crops", [])[:8],
            "latest_observations": _observation_tail(identity_rows),
            "time_series": _time_series(identity_rows),
            "traits_cm": traits,
        }

    events: list[dict[str, Any]] = [
        {
            "type": "observation_batch_ingested",
            "observations": len(rows),
            "known_observations": len(rows) - len(unknown_rows),
            "unknown_observations": len(unknown_rows),
            "identity_count": len(identities),
        }
    ]
    events.extend(_review_events(review_rows))
    if update_report:
        events.append(
            {
                "type": "gallery_updated",
                "job": update_report.get("job"),
                "gallery": update_report.get("gallery"),
                "new_identities": update_report.get("new_identities_from_job", []),
                "samples_per_identity": update_report.get("samples_per_identity", {}),
            }
        )

    memory = {
        "schema_version": "0.1.0",
        "updated_at_unix": int(time.time()),
        "sources": {
            "observations_csv": str(observations_csv),
            "profiles_json": str(profiles_json) if profiles_json else None,
            "review_decisions_csv": str(review_decisions_csv) if review_decisions_csv else None,
            "update_report_json": str(update_report_json) if update_report_json else None,
        },
        "summary": {
            "identities": len(identities),
            "observations": len(rows),
            "known_observations": len(rows) - len(unknown_rows),
            "unknown_observations": len(unknown_rows),
            "new_identities_from_latest_update": sorted(new_ids_from_job),
        },
        "identities": identities,
        "unknown_observations": [
            {
                "observation_id": row.get("observation_id", ""),
                "frame_id": row.get("frame_id", ""),
                "camera_id": row.get("camera_id", ""),
                "crop": row.get("crop", ""),
                "reid_score": _float(row.get("reid_score")),
                "topk_json": row.get("topk_json", ""),
            }
            for row in unknown_rows
        ],
        "events": events,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "identity_memory.json", memory)
    write_identity_memory_markdown(output_dir / "identity_memory_summary.md", memory)
    return memory


def write_identity_memory_markdown(path: str | Path, memory: dict[str, Any]) -> None:
    path = Path(path)
    lines = [
        "# Lifelong Fish Identity Memory",
        "",
        "## Summary",
        "",
        f"- Identities: {memory['summary']['identities']}",
        f"- Observations: {memory['summary']['observations']}",
        f"- Known observations: {memory['summary']['known_observations']}",
        f"- Unknown observations: {memory['summary']['unknown_observations']}",
        f"- New identities from latest update: {', '.join(memory['summary']['new_identities_from_latest_update']) or 'none'}",
        "",
        "## Identity Records",
        "",
        "| ID | Obs. | Frames | Avg score | TL mean cm | BH mean cm | Gallery samples | New in update |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for reid_id, record in sorted(memory["identities"].items()):
        frame_range = record.get("frame_range", {})
        frames = f"{frame_range.get('first_frame')}-{frame_range.get('last_frame')}"
        tl = record["traits_cm"].get("total_length_cm", {}).get("mean")
        bh = record["traits_cm"].get("body_height_cm", {}).get("mean")
        lines.append(
            "| "
            + " | ".join(
                [
                    reid_id,
                    str(record.get("observations")),
                    frames,
                    str(record.get("avg_reid_score")),
                    str(tl),
                    str(bh),
                    str(record.get("gallery_samples")),
                    "yes" if record.get("is_new_identity_from_latest_update") else "no",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Events",
            "",
        ]
    )
    for event in memory.get("events", []):
        lines.append(f"- `{event.get('type')}`: {json.dumps(event, ensure_ascii=False)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

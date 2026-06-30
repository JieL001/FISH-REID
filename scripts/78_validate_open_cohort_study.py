from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SESSION_COLUMNS = {
    "session_id",
    "date",
    "tank_id",
    "camera_id",
}
EVENT_COLUMNS = {
    "event_id",
    "fish_id",
    "event_type",
    "effective_session_id",
    "effective_date",
}
DEFAULT_TARGETS = {
    "known_identities": 50,
    "instances": 1000,
    "sessions": 10,
    "cameras": 2,
    "tracklets": 50,
    "months": 1.0,
    "geometry_fraction": 0.8,
    "new_or_unknown_events": 1,
    "retirement_events": 1,
}
GEOMETRY_FIELDS = {
    "total_length_cm",
    "body_length_cm",
    "body_height_cm",
    "caudal_peduncle_length_cm",
    "caudal_peduncle_height_cm",
    "eye_diameter_cm",
    "width_cm",
}
NEW_EVENT_TYPES = {"new_candidate", "review_confirmed_new", "unknown_candidate", "enrollment_new"}
RETIRE_EVENT_TYPES = {"retirement", "retired", "removed"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _month_span(dates: list[date]) -> float:
    if len(dates) < 2:
        return 0.0
    delta_days = (max(dates) - min(dates)).days
    return round(delta_days / 30.4375, 3)


def _iter_images(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _load_protocol(dataset: Path, protocol_path: str | Path | None) -> dict[str, Any]:
    candidates = []
    if protocol_path:
        candidates.append(Path(protocol_path))
    candidates.extend(
        [
            dataset / "metadata" / "open_cohort_protocol.json",
            dataset / "open_cohort_protocol.json",
        ]
    )
    for path in candidates:
        if path.exists():
            return read_json(path)
    return {"target_minimums": DEFAULT_TARGETS, "name": "default_open_cohort_targets"}


def validate_open_cohort_study(
    dataset: str | Path,
    output: str | Path | None = None,
    protocol: str | Path | None = None,
) -> dict[str, Any]:
    dataset = Path(dataset)
    image_dir = dataset / "images"
    anno_dir = dataset / "annotations"
    metadata_dir = dataset / "metadata"
    session_path = metadata_dir / "capture_sessions.csv"
    events_path = metadata_dir / "cohort_events.csv"
    protocol_payload = _load_protocol(dataset, protocol)
    targets = dict(DEFAULT_TARGETS)
    targets.update(protocol_payload.get("target_minimums", {}) or {})

    errors: list[str] = []
    warnings: list[str] = []
    if not image_dir.is_dir():
        errors.append(f"Missing images directory: {image_dir}")
    if not anno_dir.is_dir():
        errors.append(f"Missing annotations directory: {anno_dir}")
    if not metadata_dir.is_dir():
        warnings.append(f"Missing metadata directory: {metadata_dir}")

    images = _iter_images(image_dir)
    image_names = {p.name for p in images}
    annotations = sorted(anno_dir.glob("*.json")) if anno_dir.is_dir() else []
    sessions = _read_csv(session_path)
    events = _read_csv(events_path)

    if not sessions:
        warnings.append("Missing or empty metadata/capture_sessions.csv")
    else:
        missing = SESSION_COLUMNS - set(sessions[0].keys())
        if missing:
            errors.append(f"capture_sessions.csv missing columns: {sorted(missing)}")
    if not events:
        warnings.append("Missing or empty metadata/cohort_events.csv")
    else:
        missing = EVENT_COLUMNS - set(events[0].keys())
        if missing:
            errors.append(f"cohort_events.csv missing columns: {sorted(missing)}")

    session_dates: dict[str, date] = {}
    session_cameras: set[str] = set()
    session_tanks: set[str] = set()
    for row in sessions:
        sid = str(row.get("session_id", "")).strip()
        d = _parse_date(row.get("date"))
        if sid and d:
            session_dates[sid] = d
        if row.get("camera_id"):
            session_cameras.add(str(row["camera_id"]))
        if row.get("tank_id"):
            session_tanks.add(str(row["tank_id"]))

    event_counts = Counter(str(row.get("event_type", "")).strip() for row in events)
    event_dates = [_parse_date(row.get("effective_date")) for row in events]
    event_dates = [d for d in event_dates if d is not None]

    fish_ids: set[str] = set()
    active_ids: set[str] = set()
    unknown_or_new_instances = 0
    retired_instances = 0
    instance_count = 0
    geometry_count = 0
    geometry_complete_count = 0
    annotation_sessions: set[str] = set()
    annotation_cameras: set[str] = set()
    annotation_tanks: set[str] = set()
    annotation_dates: list[date] = []
    tracklet_ids: set[str] = set()
    tracklet_identity_counts: dict[str, Counter] = defaultdict(Counter)
    image_instance_counts = Counter()

    for anno_path in annotations:
        try:
            payload = read_json(anno_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Cannot read {anno_path}: {exc}")
            continue
        image_name = payload.get("image")
        if image_name and image_names and image_name not in image_names:
            errors.append(f"{anno_path.name}: image not found under images/: {image_name}")
        session_id = str(payload.get("session_id", "")).strip()
        if session_id:
            annotation_sessions.add(session_id)
        camera_id = str(payload.get("camera_id", "")).strip()
        if camera_id:
            annotation_cameras.add(camera_id)
        tank_id = str(payload.get("tank_id", "")).strip()
        if tank_id:
            annotation_tanks.add(tank_id)
        d = _parse_date(payload.get("timestamp")) or session_dates.get(session_id)
        if d:
            annotation_dates.append(d)

        instances = payload.get("instances", [])
        if not isinstance(instances, list):
            errors.append(f"{anno_path.name}: missing instances list")
            continue
        image_instance_counts[image_name or anno_path.name] = len(instances)
        for idx, inst in enumerate(instances):
            if not isinstance(inst, dict):
                errors.append(f"{anno_path.name} instance {idx}: instance is not an object")
                continue
            instance_count += 1
            fish_id = inst.get("fish_id")
            state = str(inst.get("identity_state", "active" if fish_id else "unknown")).strip()
            if fish_id:
                fish_id = str(fish_id)
                fish_ids.add(fish_id)
                if state == "active":
                    active_ids.add(fish_id)
            if state in {"unknown", "new_candidate"} or not fish_id:
                unknown_or_new_instances += 1
            if state == "retired":
                retired_instances += 1
            tracklet_id = str(inst.get("tracklet_id", "")).strip()
            if tracklet_id:
                tracklet_ids.add(tracklet_id)
                if fish_id:
                    tracklet_identity_counts[tracklet_id][str(fish_id)] += 1
            geometry = inst.get("geometry") or inst.get("metrics") or {}
            if isinstance(geometry, dict) and geometry:
                geometry_count += 1
                if GEOMETRY_FIELDS.issubset(set(geometry.keys())):
                    geometry_complete_count += 1
            if not inst.get("bbox_xyxy"):
                errors.append(f"{anno_path.name} instance {idx}: missing bbox_xyxy")
            if not inst.get("length_keypoints") and "length_cm" not in inst:
                warnings.append(f"{anno_path.name} instance {idx}: missing length keypoints/length_cm")
            if not inst.get("width_keypoints") and "width_cm" not in inst:
                warnings.append(f"{anno_path.name} instance {idx}: missing width keypoints/width_cm")

    all_dates = annotation_dates + list(session_dates.values()) + event_dates
    camera_count = len(annotation_cameras | session_cameras)
    tank_count = len(annotation_tanks | session_tanks)
    session_count = len(annotation_sessions | set(session_dates))
    geometry_fraction = geometry_count / instance_count if instance_count else 0.0
    geometry_complete_fraction = geometry_complete_count / instance_count if instance_count else 0.0
    months = _month_span(all_dates)
    new_event_count = sum(count for event, count in event_counts.items() if event in NEW_EVENT_TYPES)
    retired_event_count = sum(count for event, count in event_counts.items() if event in RETIRE_EVENT_TYPES)
    mixed_tracklets = {
        tracklet_id: dict(counter)
        for tracklet_id, counter in tracklet_identity_counts.items()
        if len(counter) > 1
    }
    if mixed_tracklets:
        warnings.append(f"{len(mixed_tracklets)} tracklets contain multiple fish IDs.")

    gates = {
        "has_min_known_identities": len(fish_ids) >= int(targets["known_identities"]),
        "has_min_instances": instance_count >= int(targets["instances"]),
        "has_min_sessions": session_count >= int(targets["sessions"]),
        "has_min_cameras": camera_count >= int(targets["cameras"]),
        "has_min_tracklets": len(tracklet_ids) >= int(targets["tracklets"]),
        "has_longitudinal_span": months >= float(targets["months"]),
        "has_geometry": geometry_fraction >= float(targets["geometry_fraction"]),
        "has_new_or_unknown_events": (new_event_count + unknown_or_new_instances) >= int(
            targets["new_or_unknown_events"]
        ),
        "has_retirement_events": (retired_event_count + retired_instances) >= int(
            targets["retirement_events"]
        ),
    }
    open_cohort_protocol_ready = (
        len(errors) == 0
        and gates["has_min_known_identities"]
        and gates["has_min_instances"]
        and gates["has_min_sessions"]
        and gates["has_min_cameras"]
        and gates["has_min_tracklets"]
        and gates["has_new_or_unknown_events"]
        and gates["has_retirement_events"]
    )
    longitudinal_ready = open_cohort_protocol_ready and gates["has_longitudinal_span"]
    strong_paper_ready = longitudinal_ready and gates["has_geometry"] and tank_count >= 2
    if not open_cohort_protocol_ready:
        warnings.append("Dataset is not yet sufficient for real open-cohort validation.")
    if not longitudinal_ready:
        warnings.append("Dataset is not yet sufficient for real longitudinal growth/drift claims.")

    report = {
        "dataset": str(dataset),
        "valid_files": len(errors) == 0,
        "protocol_name": protocol_payload.get("name"),
        "target_minimums": targets,
        "images": len(images),
        "annotations": len(annotations),
        "instances": instance_count,
        "identity_count": len(fish_ids),
        "active_identity_count": len(active_ids),
        "session_count": session_count,
        "camera_count": camera_count,
        "tank_count": tank_count,
        "tracklet_count": len(tracklet_ids),
        "month_span": months,
        "new_event_count": new_event_count,
        "retirement_event_count": retired_event_count,
        "unknown_or_new_instances": unknown_or_new_instances,
        "retired_instances": retired_instances,
        "geometry_fraction": round(geometry_fraction, 4),
        "geometry_complete_fraction": round(geometry_complete_fraction, 4),
        "image_instance_count_min": min(image_instance_counts.values(), default=0),
        "image_instance_count_max": max(image_instance_counts.values(), default=0),
        "event_counts": dict(event_counts),
        "gates": gates,
        "open_cohort_protocol_ready": open_cohort_protocol_ready,
        "longitudinal_ready": longitudinal_ready,
        "strong_paper_ready": strong_paper_ready,
        "mixed_tracklets": mixed_tracklets,
        "errors": errors,
        "warnings": warnings,
    }
    if output:
        output = Path(output)
        write_json(output, report)
        _write_markdown(output.with_suffix(".md"), report)
    return report


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Open-cohort study validation report",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Valid files: `{report['valid_files']}`",
        f"- Open-cohort protocol ready: `{report['open_cohort_protocol_ready']}`",
        f"- Longitudinal ready: `{report['longitudinal_ready']}`",
        f"- Strong-paper ready: `{report['strong_paper_ready']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in [
        "images",
        "annotations",
        "instances",
        "identity_count",
        "session_count",
        "camera_count",
        "tank_count",
        "tracklet_count",
        "month_span",
        "new_event_count",
        "retirement_event_count",
        "unknown_or_new_instances",
        "retired_instances",
        "geometry_fraction",
        "geometry_complete_fraction",
    ]:
        lines.append(f"| {key} | {report[key]} |")
    lines.extend(["", "## Gates", "", "| Gate | Passed |", "|---|---:|"])
    for key, value in report["gates"].items():
        lines.append(f"| {key} | `{value}` |")
    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend([f"- {item}" for item in report["errors"]])
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend([f"- {item}" for item in report["warnings"][:50]])
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Use `open_cohort_protocol_ready` for real new/retired identity claims.",
            "Use `longitudinal_ready` for real growth or appearance-drift claims.",
            "Use `strong_paper_ready` only when the dataset also has sufficient geometry and at least two tanks.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--output", default=str(ROOT / "outputs/open_cohort_study_validation/open_cohort_study_report.json"))
    args = parser.parse_args()
    report = validate_open_cohort_study(args.dataset, output=args.output, protocol=args.protocol)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

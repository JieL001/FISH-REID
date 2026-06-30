from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CollectionTargets:
    identities: int
    months: int
    tanks: int
    cameras: int
    sessions_per_week: int
    frames_per_session: int
    annotated_frames_per_session: int
    new_identity_events: int
    retired_identity_events: int
    tracklets_per_session: int
    review_seconds_per_instance: float


def _ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / max(b, 1)))


def _month_date(start: date, month_index: int) -> date:
    return start + timedelta(days=int(round(month_index * 30.4375)))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_capture_schedule(targets: CollectionTargets, start: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_weeks = max(1, int(math.ceil(targets.months * 4.345)))
    session_index = 1
    for week in range(total_weeks):
        week_start = start + timedelta(days=7 * week)
        for session_in_week in range(targets.sessions_per_week):
            day_offset = round(session_in_week * 7 / max(targets.sessions_per_week, 1))
            capture_date = week_start + timedelta(days=day_offset)
            for tank in range(1, targets.tanks + 1):
                for camera in range(1, targets.cameras + 1):
                    rows.append(
                        {
                            "session_id": f"S{session_index:04d}",
                            "date": capture_date.isoformat(),
                            "week": week + 1,
                            "month_index": min(targets.months, int((capture_date - start).days / 30.4375) + 1),
                            "tank_id": f"T{tank:02d}",
                            "camera_id": f"c{camera}",
                            "planned_frames": targets.frames_per_session,
                            "planned_annotated_frames": targets.annotated_frames_per_session,
                            "expected_tracklets": targets.tracklets_per_session,
                            "purpose": "longitudinal_open_cohort_capture",
                        }
                    )
                    session_index += 1
    return rows


def build_event_plan(targets: CollectionTargets, start: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.append(
        {
            "event_id": "E0001",
            "event_type": "initial_enrollment",
            "planned_date": start.isoformat(),
            "fish_count": targets.identities,
            "protocol_role": "active known cohort for calibration and reference gallery",
        }
    )
    for idx in range(targets.new_identity_events):
        month = 1 + idx % max(targets.months, 1)
        rows.append(
            {
                "event_id": f"E_NEW_{idx + 1:03d}",
                "event_type": "new_identity_entry",
                "planned_date": _month_date(start, month).isoformat(),
                "fish_count": max(1, targets.identities // 20),
                "protocol_role": "unknown rejection, enrollment, and new-ID discovery",
            }
        )
    for idx in range(targets.retired_identity_events):
        month = 1 + (idx + targets.new_identity_events) % max(targets.months, 1)
        rows.append(
            {
                "event_id": f"E_RET_{idx + 1:03d}",
                "event_type": "identity_retirement",
                "planned_date": _month_date(start, month).isoformat(),
                "fish_count": max(1, targets.identities // 25),
                "protocol_role": "retired-ID rejection and active registry update",
            }
        )
    return rows


def build_annotation_workload(
    targets: CollectionTargets,
    schedule: list[dict[str, Any]],
    event_plan: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    total_capture_sessions = len(schedule)
    annotated_frames = total_capture_sessions * targets.annotated_frames_per_session
    tracklets = total_capture_sessions * targets.tracklets_per_session
    instances = tracklets
    review_hours = instances * targets.review_seconds_per_instance / 3600.0
    new_event_fish = sum(int(row["fish_count"]) for row in event_plan if row["event_type"] == "new_identity_entry")
    retired_event_fish = sum(int(row["fish_count"]) for row in event_plan if row["event_type"] == "identity_retirement")
    reference_crops = targets.identities * max(30, targets.cameras * targets.months * 5)
    return [
        {
            "item": "capture_sessions",
            "count": total_capture_sessions,
            "notes": "tank-camera-session rows in capture_schedule.csv",
        },
        {
            "item": "annotated_frames",
            "count": annotated_frames,
            "notes": "frames needing boxes, masks/keypoints, camera/date/session metadata",
        },
        {
            "item": "identity_tracklets",
            "count": tracklets,
            "notes": "minimum tracklet-level identity units for IDF1 and switch/hour metrics",
        },
        {
            "item": "identity_instances",
            "count": instances,
            "notes": "approximate reviewed fish instances used for identity and geometry labels",
        },
        {
            "item": "reference_crops",
            "count": reference_crops,
            "notes": "recommended gallery/enrollment crops across cameras and months",
        },
        {
            "item": "new_identity_event_fish",
            "count": new_event_fish,
            "notes": "fish deliberately entering after initial enrollment",
        },
        {
            "item": "retired_identity_event_fish",
            "count": retired_event_fish,
            "notes": "fish removed from active registry and used for retired-ID rejection",
        },
        {
            "item": "manual_review_hours",
            "count": round(review_hours, 2),
            "notes": f"at {targets.review_seconds_per_instance:g} seconds per instance",
        },
    ]


def build_protocol_split_plan(targets: CollectionTargets, start: date) -> dict[str, Any]:
    known_holdout = max(5, int(round(targets.identities * 0.15)))
    future_month = max(2, targets.months)
    hardest_camera = f"c{targets.cameras}" if targets.cameras else "c1"
    return {
        "scope_boundary": (
            "All protocols are open-cohort or closed-cohort identity-maintenance tests; "
            "do not claim cross-farm generalization unless another farm is sampled."
        ),
        "protocols": [
            {
                "name": "P0_reference_closed_cohort",
                "train_or_gallery": "initial enrollment identities and early sessions",
                "query": "same known cohort under fixed allowlist",
                "purpose": "baseline continuity with the current FishReID-style result",
                "minimum_evidence": "rank-1, mAP, IDF1, identity-switch/hour",
            },
            {
                "name": "P1_long_gap_temporal",
                "train_or_gallery": "early sessions with near-frame exclusion",
                "query": "sessions separated by >=30s, >=60s, and session-level gaps",
                "purpose": "test whether gains survive temporal separation",
                "minimum_evidence": "rank-1/mAP plus unsafe auto-acceptance under risk control",
            },
            {
                "name": "P2_future_month",
                "train_or_gallery": "months 1 to max(1, M-1)",
                "query": f"month {future_month} onward",
                "purpose": "test growth and appearance drift in the same cohort",
                "minimum_evidence": "IDF1, per-day continuity, posterior margin drift",
            },
            {
                "name": "P3_camera_held_out",
                "train_or_gallery": f"all cameras except {hardest_camera}",
                "query": f"held-out {hardest_camera}",
                "purpose": "test viewpoint shift without claiming cross-site generalization",
                "minimum_evidence": "rank-1/mAP, review rate, unknown false accept rate",
            },
            {
                "name": "P4_unseen_identity_open_set",
                "train_or_gallery": f"registered fish excluding {known_holdout} identity holdouts",
                "query": "held-out identities mixed with active registered identities",
                "purpose": "new/unknown fish rejection and non-exhaustive identity inference",
                "minimum_evidence": "unknown AUROC, FPR@95TPR, unknown recall, conformal set size",
            },
            {
                "name": "P5_open_cohort_events",
                "train_or_gallery": "active registry updated over time",
                "query": "active, new-entry, and retired fish events",
                "purpose": "test new fish enrollment, retired fish rejection, and registry updates",
                "minimum_evidence": "safe-action rate, unsafe auto-acceptance, enrollment purity/recall",
            },
            {
                "name": "P6_active_reimaging_loop",
                "train_or_gallery": "baseline registry plus targeted re-imaging for chronic confusers",
                "query": "same hard pairs before and after targeted re-imaging",
                "purpose": "convert persistent confusion graph into active data acquisition evidence",
                "minimum_evidence": "hard-pair error reduction, review burden reduction, margin gain",
            },
        ],
        "recommended_start_date": start.isoformat(),
        "minimum_known_holdout_identities": known_holdout,
    }


def build_collection_plan(targets: CollectionTargets, start: date, output: str | Path) -> dict[str, Any]:
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    schedule = build_capture_schedule(targets, start)
    event_plan = build_event_plan(targets, start)
    workload = build_annotation_workload(targets, schedule, event_plan)
    split_plan = build_protocol_split_plan(targets, start)

    totals = {
        "planned_capture_rows": len(schedule),
        "planned_video_sessions": len(schedule),
        "planned_months": targets.months,
        "planned_tanks": targets.tanks,
        "planned_cameras": targets.cameras,
        "planned_identities": targets.identities,
        "planned_new_identity_events": targets.new_identity_events,
        "planned_retired_identity_events": targets.retired_identity_events,
        "planned_annotated_frames": next(row["count"] for row in workload if row["item"] == "annotated_frames"),
        "planned_identity_tracklets": next(row["count"] for row in workload if row["item"] == "identity_tracklets"),
        "estimated_manual_review_hours": next(row["count"] for row in workload if row["item"] == "manual_review_hours"),
    }
    readiness_flags = {
        "supports_open_set_holdout": targets.identities >= 50,
        "supports_camera_held_out": targets.cameras >= 2,
        "supports_longitudinal_growth": targets.months >= 3,
        "supports_open_cohort_events": targets.new_identity_events > 0 and targets.retired_identity_events > 0,
        "strong_open_cohort_paper_target": (
            targets.identities >= 200
            and targets.months >= 3
            and targets.cameras >= 3
            and targets.tanks >= 2
            and targets.new_identity_events >= 2
            and targets.retired_identity_events >= 1
        ),
    }
    report = {
        "plan_type": "prospective_open_cohort_collection_plan",
        "targets": asdict(targets),
        "totals": totals,
        "readiness_flags": readiness_flags,
        "required_metadata": [
            "metadata/capture_sessions.csv",
            "metadata/cohort_events.csv",
            "metadata/open_cohort_protocol.json",
            "per-frame annotation JSON with session_id, camera_id, tracklet_id, fish_id, identity_state, bbox, geometry",
        ],
        "scope_guardrails": [
            "This is a prospective data plan, not experimental evidence.",
            "Do not claim open-set or longitudinal performance until scripts/78_validate_open_cohort_study.py passes on real collected data.",
            "Do not claim cross-farm generalization unless another farm/facility appears in the metadata and evaluation split.",
        ],
        "outputs": {
            "capture_schedule_csv": "capture_schedule.csv",
            "cohort_event_plan_csv": "cohort_event_plan.csv",
            "annotation_workload_csv": "annotation_workload.csv",
            "protocol_split_plan_json": "protocol_split_plan.json",
            "markdown_report": "open_cohort_collection_plan.md",
        },
    }

    _write_csv(output / "capture_schedule.csv", schedule)
    _write_csv(output / "cohort_event_plan.csv", event_plan)
    _write_csv(output / "annotation_workload.csv", workload)
    _write_json(output / "protocol_split_plan.json", split_plan)
    _write_json(output / "open_cohort_collection_plan.json", report)
    (output / "open_cohort_collection_plan.md").write_text(
        render_markdown(report, split_plan, workload),
        encoding="utf-8",
    )
    return report


def render_markdown(report: dict[str, Any], split_plan: dict[str, Any], workload: list[dict[str, Any]]) -> str:
    lines = [
        "# Prospective Open-Cohort Collection Plan",
        "",
        "This file is a planning artifact for the upgraded open-cohort fish identity-maintenance study. "
        "It is not performance evidence.",
        "",
        "## Targets",
        "",
    ]
    for key, value in report["targets"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Readiness Flags", ""])
    for key, value in report["readiness_flags"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Annotation Workload", "", "| Item | Count | Notes |", "|---|---:|---|"])
    for row in workload:
        lines.append(f"| {row['item']} | {row['count']} | {row['notes']} |")
    lines.extend(["", "## Protocol Split Plan", ""])
    for protocol in split_plan["protocols"]:
        lines.extend(
            [
                f"### {protocol['name']}",
                "",
                f"- Train/gallery: {protocol['train_or_gallery']}",
                f"- Query: {protocol['query']}",
                f"- Purpose: {protocol['purpose']}",
                f"- Minimum evidence: {protocol['minimum_evidence']}",
                "",
            ]
        )
    lines.extend(["## Guardrails", ""])
    for item in report["scope_guardrails"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/open_cohort_collection_plan")
    parser.add_argument("--start-date", default="2026-01-01")
    parser.add_argument("--identities", type=int, default=200)
    parser.add_argument("--months", type=int, default=3)
    parser.add_argument("--tanks", type=int, default=2)
    parser.add_argument("--cameras", type=int, default=3)
    parser.add_argument("--sessions-per-week", type=int, default=3)
    parser.add_argument("--frames-per-session", type=int, default=5000)
    parser.add_argument("--annotated-frames-per-session", type=int, default=120)
    parser.add_argument("--new-identity-events", type=int, default=3)
    parser.add_argument("--retired-identity-events", type=int, default=2)
    parser.add_argument("--tracklets-per-session", type=int, default=80)
    parser.add_argument("--review-seconds-per-instance", type=float, default=18.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = date.fromisoformat(args.start_date)
    targets = CollectionTargets(
        identities=args.identities,
        months=args.months,
        tanks=args.tanks,
        cameras=args.cameras,
        sessions_per_week=args.sessions_per_week,
        frames_per_session=args.frames_per_session,
        annotated_frames_per_session=args.annotated_frames_per_session,
        new_identity_events=args.new_identity_events,
        retired_identity_events=args.retired_identity_events,
        tracklets_per_session=args.tracklets_per_session,
        review_seconds_per_instance=args.review_seconds_per_instance,
    )
    report = build_collection_plan(targets, start, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

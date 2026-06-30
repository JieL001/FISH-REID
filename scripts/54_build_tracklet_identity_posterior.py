from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.tracklet_identity import aggregate_tracklet, assign_tracklets, flatten_result_payloads
from fish_industrial.utils import read_json, write_json


def _load_payloads(results: Path) -> list[tuple[str, dict[str, Any]]]:
    payloads = []
    for path in sorted(results.glob("*.json")):
        payloads.append((path.name, read_json(path)))
    return payloads


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tracklet_id",
        "camera_id",
        "start_frame",
        "end_frame",
        "observations",
        "top_id",
        "top_posterior",
        "second_id",
        "second_posterior",
        "posterior_margin",
        "identity_switch_count",
        "action",
        "reason",
        "review_required",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _report_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Tracklet-level identity posterior report",
        "",
        "This report aggregates per-frame ReID/Bayesian decisions into video-level identity evidence.",
        "",
        "## Summary",
        "",
        f"- Results directory: `{summary['results']}`",
        f"- Output directory: `{summary['output']}`",
        f"- Grouping mode: `{summary['grouping_mode']}`",
        f"- Instances: {summary['instances']}",
        f"- Tracklets: {summary['tracklets']}",
        f"- Auto-accepted tracklets: {summary['auto_accepted_tracklets']}",
        f"- Review-required tracklets: {summary['review_required_tracklets']}",
        f"- Identity switches inside tracklets: {summary['identity_switches']}",
        "",
        "## Tracklet Decisions",
        "",
        "| Tracklet | Camera | Frames | Obs. | Top ID | Posterior | Margin | Switches | Action |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {tracklet_id} | {camera_id} | {start_frame}-{end_frame} | {observations} | "
            "{top_id} | {top_posterior:.4f} | {posterior_margin:.4f} | "
            "{identity_switch_count} | {action} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `tracklet_auto_accept` means the accumulated identity posterior is stable enough for automatic logging.",
            "- `tracklet_manual_review` means the sequence is too short, internally inconsistent, or identity posterior is ambiguous.",
            "- This layer is the engineering bridge from crop-level ReID to open-cohort video identity maintenance.",
            "",
        ]
    )
    return "\n".join(lines)


def build_tracklet_identity_posterior(
    results: str | Path,
    output: str | Path,
    grouping_mode: str = "auto",
    iou_threshold: float = 0.10,
    max_center_distance: float = 140.0,
    max_frame_gap: int = 3,
    auto_accept_posterior: float = 0.92,
    min_margin: float = 0.20,
    min_observations: int = 2,
    max_switches: int = 0,
    write_enriched_results: bool = True,
) -> dict[str, Any]:
    results = Path(results)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    payloads = _load_payloads(results)
    records = flatten_result_payloads(payloads)
    groups = assign_tracklets(
        records,
        mode=grouping_mode,
        iou_threshold=iou_threshold,
        max_center_distance=max_center_distance,
        max_frame_gap=max_frame_gap,
    )

    tracklet_rows = [
        aggregate_tracklet(
            tracklet_id,
            rows,
            auto_accept_posterior=auto_accept_posterior,
            min_margin=min_margin,
            min_observations=min_observations,
            max_switches=max_switches,
        )
        for tracklet_id, rows in sorted(groups.items())
    ]
    tracklet_map = {row["tracklet_id"]: row for row in tracklet_rows}

    if write_enriched_results:
        output_results = output / "results"
        output_results.mkdir(parents=True, exist_ok=True)
        by_file: dict[str, dict[str, Any]] = {name: payload for name, payload in payloads}
        records_by_file_instance = {
            (row["_result_file"], str(row["_instance_id"])): row for row in records
        }
        for file_name, payload in by_file.items():
            for idx, inst in enumerate(payload.get("instances", [])):
                key = (file_name, str(inst.get("instance_id", idx)))
                row = records_by_file_instance.get(key)
                if not row:
                    continue
                assigned = row.get("_assigned_tracklet_id")
                if assigned not in tracklet_map:
                    continue
                trow = tracklet_map[assigned]
                inst["tracklet_id"] = assigned
                inst["tracklet_top_id"] = trow["top_id"]
                inst["tracklet_top_posterior"] = trow["top_posterior"]
                inst["tracklet_action"] = trow["action"]
                inst["tracklet_review_required"] = trow["review_required"]
            write_json(output_results / file_name, payload)

    csv_path = output / "tracklet_identity_posteriors.csv"
    _write_csv(csv_path, tracklet_rows)
    write_json(output / "tracklet_identity_posteriors.json", {"tracklets": tracklet_rows})

    action_counts = Counter(row["action"] for row in tracklet_rows)
    summary = {
        "results": str(results),
        "output": str(output),
        "grouping_mode": grouping_mode,
        "instances": len(records),
        "tracklets": len(tracklet_rows),
        "auto_accept_posterior": auto_accept_posterior,
        "min_margin": min_margin,
        "min_observations": min_observations,
        "max_switches": max_switches,
        "action_counts": dict(action_counts),
        "auto_accepted_tracklets": action_counts.get("tracklet_auto_accept", 0),
        "review_required_tracklets": sum(1 for row in tracklet_rows if row["review_required"]),
        "identity_switches": sum(int(row["identity_switch_count"]) for row in tracklet_rows),
        "tracklet_csv": str(csv_path),
    }
    write_json(output / "tracklet_identity_summary.json", summary)
    (output / "tracklet_identity_report.md").write_text(_report_markdown(summary, tracklet_rows), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/bayesian_identity_decisions/results"))
    parser.add_argument("--output", default=str(ROOT / "outputs/tracklet_identity_posteriors"))
    parser.add_argument("--grouping-mode", choices=["auto", "explicit", "spatial", "identity"], default="auto")
    parser.add_argument("--iou-threshold", type=float, default=0.10)
    parser.add_argument("--max-center-distance", type=float, default=140.0)
    parser.add_argument("--max-frame-gap", type=int, default=3)
    parser.add_argument("--auto-accept-posterior", type=float, default=0.92)
    parser.add_argument("--min-margin", type=float, default=0.20)
    parser.add_argument("--min-observations", type=int, default=2)
    parser.add_argument("--max-switches", type=int, default=0)
    parser.add_argument("--no-enriched-results", action="store_true")
    args = parser.parse_args()
    summary = build_tracklet_identity_posterior(
        results=args.results,
        output=args.output,
        grouping_mode=args.grouping_mode,
        iou_threshold=args.iou_threshold,
        max_center_distance=args.max_center_distance,
        max_frame_gap=args.max_frame_gap,
        auto_accept_posterior=args.auto_accept_posterior,
        min_margin=args.min_margin,
        min_observations=args.min_observations,
        max_switches=args.max_switches,
        write_enriched_results=not args.no_enriched_results,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

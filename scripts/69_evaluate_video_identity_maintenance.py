from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"1", "true", "yes", "y"}


def _load_instances(results: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for idx, inst in enumerate(payload.get("instances", [])):
            row = dict(inst)
            row["_result_file"] = path.name
            row["_image"] = inst.get("image", payload.get("image", ""))
            row["_frame_id"] = int(inst.get("frame_id", payload.get("frame_id", 0)) or 0)
            row["_instance_index"] = idx
            rows.append(row)
    return rows


def _prediction_id(row: dict[str, Any], mode: str) -> str:
    if mode == "tracklet":
        return str(row.get("tracklet_top_id") or row.get("bayesian_top_id") or row.get("predicted_id") or "UNKNOWN")
    if mode == "bayesian":
        return str(row.get("bayesian_top_id") or row.get("predicted_id") or "UNKNOWN")
    if mode == "raw":
        return str(row.get("predicted_id") or "UNKNOWN")
    raise ValueError(f"Unsupported prediction mode: {mode}")


def _review_required(row: dict[str, Any], mode: str) -> bool:
    if mode == "tracklet" and "tracklet_review_required" in row:
        return _as_bool(row["tracklet_review_required"])
    if mode == "bayesian" and "bayesian_review_required" in row:
        return _as_bool(row["bayesian_review_required"])
    return False


def _source_id(row: dict[str, Any]) -> str:
    return str(row.get("source_fish_id") or row.get("fish_id") or "")


def _tracklet_id(row: dict[str, Any]) -> str:
    raw = str(row.get("tracklet_id") or "").strip()
    if raw:
        return raw
    return f"{row.get('camera_id', 'c1')}_frame{row['_frame_id']:06d}_inst{row.get('instance_id', row['_instance_index'])}"


def _load_event_protocol(path: str | Path | None) -> dict[str, set[str]]:
    if not path:
        return {"active": set(), "new": set(), "retired": set()}
    payload = read_json(path)
    return {
        "active": set(str(v) for v in payload.get("active_ids", [])),
        "new": set(str(v) for v in payload.get("new_ids", [])),
        "retired": set(str(v) for v in payload.get("retired_ids", [])),
    }


def _event_type(source: str, event_sets: dict[str, set[str]]) -> str:
    if source in event_sets["active"]:
        return "active_known"
    if source in event_sets["new"]:
        return "new_unenrolled"
    if source in event_sets["retired"]:
        return "retired_identity"
    return "known_or_unspecified"


def _evaluate_observations(
    rows: list[dict[str, Any]],
    mode: str,
    event_sets: dict[str, set[str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    decisions: list[dict[str, Any]] = []
    idtp = 0
    idfp = 0
    idfn = 0
    reviewed = 0
    correct = 0
    wrong_known = 0
    false_unknown = 0
    event_counts = Counter()
    event_correct = Counter()
    new_event_instances = 0
    new_identity_discovery_candidates = 0
    new_identity_discoveries = 0

    for row in rows:
        source = _source_id(row)
        pred = _prediction_id(row, mode)
        review = _review_required(row, mode)
        if review:
            reviewed += 1
        event = _event_type(source, event_sets)
        event_counts[event] += 1
        if event == "new_unenrolled":
            new_event_instances += 1

        if source and pred == source:
            outcome = "correct_identity"
            correct += 1
            idtp += 1
            event_correct[event] += 1
        elif pred == "UNKNOWN" or review:
            outcome = "review_or_unknown"
            false_unknown += 1
            idfn += 1
            new_identity_discovery_candidates += 1
            if event == "new_unenrolled":
                new_identity_discoveries += 1
        else:
            outcome = "wrong_identity"
            wrong_known += 1
            idfp += 1
            idfn += 1

        decisions.append(
            {
                "image": row.get("_image", ""),
                "frame_id": row.get("_frame_id", ""),
                "instance_id": row.get("instance_id", row.get("_instance_index", "")),
                "tracklet_id": _tracklet_id(row),
                "source_fish_id": source,
                "predicted_identity": pred,
                "prediction_mode": mode,
                "event_type": event,
                "review_required": review,
                "outcome": outcome,
            }
        )

    idf1_den = 2 * idtp + idfp + idfn
    metrics = {
        "instances": len(rows),
        "identity_true_positive": idtp,
        "identity_false_positive": idfp,
        "identity_false_negative": idfn,
        "id_precision": round(idtp / max(idtp + idfp, 1), 6),
        "id_recall": round(idtp / max(idtp + idfn, 1), 6),
        "idf1": round((2 * idtp) / max(idf1_den, 1), 6),
        "observation_identity_accuracy": round(correct / max(len(rows), 1), 6),
        "wrong_known_identity_rate": round(wrong_known / max(len(rows), 1), 6),
        "review_or_unknown_rate": round(false_unknown / max(len(rows), 1), 6),
        "review_required_observations": reviewed,
        "review_required_observation_rate": round(reviewed / max(len(rows), 1), 6),
        "event_counts": dict(event_counts),
        "event_correct_counts": dict(event_correct),
        "new_identity_discovery_candidates": new_identity_discovery_candidates,
        "new_identity_discoveries": new_identity_discoveries,
        "new_identity_discovery_purity": round(
            new_identity_discoveries / max(new_identity_discovery_candidates, 1), 6
        )
        if new_identity_discovery_candidates
        else None,
        "new_identity_discovery_recall": round(
            new_identity_discoveries / max(new_event_instances, 1), 6
        )
        if new_event_instances
        else None,
    }
    return metrics, decisions


def _tracklet_rows(decisions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        groups[str(row["tracklet_id"])].append(row)

    out = []
    pure_tracklets = 0
    correct_majority = 0
    review_tracklets = 0
    new_tracklets = 0
    discovery_tracklet_candidates = 0
    new_tracklet_discoveries = 0
    for tid, rows in sorted(groups.items()):
        sources = Counter(str(row["source_fish_id"]) for row in rows)
        preds = Counter(str(row["predicted_identity"]) for row in rows)
        events = Counter(str(row["event_type"]) for row in rows)
        frames = [int(row["frame_id"]) for row in rows]
        majority_source, majority_source_count = sources.most_common(1)[0]
        majority_pred, majority_pred_count = preds.most_common(1)[0]
        majority_event = events.most_common(1)[0][0] if events else "known_or_unspecified"
        purity = majority_source_count / max(len(rows), 1)
        pred_consistency = majority_pred_count / max(len(rows), 1)
        is_pure = purity >= 0.999999
        review_required = any(_as_bool(row["review_required"]) for row in rows)
        if is_pure:
            pure_tracklets += 1
        if majority_source == majority_pred:
            correct_majority += 1
        if review_required:
            review_tracklets += 1
        if majority_event == "new_unenrolled":
            new_tracklets += 1
        if majority_pred == "UNKNOWN" or review_required:
            discovery_tracklet_candidates += 1
            if majority_event == "new_unenrolled":
                new_tracklet_discoveries += 1
        out.append(
            {
                "tracklet_id": tid,
                "start_frame": min(frames) if frames else "",
                "end_frame": max(frames) if frames else "",
                "observations": len(rows),
                "majority_source_id": majority_source,
                "majority_predicted_id": majority_pred,
                "majority_event_type": majority_event,
                "source_purity": round(purity, 6),
                "prediction_consistency": round(pred_consistency, 6),
                "majority_correct": majority_source == majority_pred,
                "review_required": review_required,
            }
        )
    metrics = {
        "tracklets": len(out),
        "pure_tracklet_rate": round(pure_tracklets / max(len(out), 1), 6),
        "tracklet_majority_accuracy": round(correct_majority / max(len(out), 1), 6),
        "tracklet_review_required": review_tracklets,
        "tracklet_review_rate": round(review_tracklets / max(len(out), 1), 6),
        "new_identity_discovery_tracklet_candidates": discovery_tracklet_candidates,
        "new_identity_tracklet_discoveries": new_tracklet_discoveries,
        "new_identity_discovery_tracklet_purity": round(
            new_tracklet_discoveries / max(discovery_tracklet_candidates, 1), 6
        )
        if discovery_tracklet_candidates
        else None,
        "new_identity_discovery_tracklet_recall": round(
            new_tracklet_discoveries / max(new_tracklets, 1), 6
        )
        if new_tracklets
        else None,
    }
    return out, metrics


def _identity_switch_metrics(
    decisions: list[dict[str, Any]],
    fps: float,
) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        source = str(row["source_fish_id"])
        if source:
            by_source[source].append(row)

    total_switches = 0
    identity_rows = []
    all_frames: list[int] = []
    for source, rows in sorted(by_source.items()):
        rows = sorted(rows, key=lambda row: (int(row["frame_id"]), str(row["instance_id"])))
        preds = [str(row["predicted_identity"]) for row in rows]
        frames = [int(row["frame_id"]) for row in rows]
        switches = sum(1 for left, right in zip(preds, preds[1:]) if left != right)
        total_switches += switches
        all_frames.extend(frames)
        identity_rows.append(
            {
                "source_fish_id": source,
                "observations": len(rows),
                "start_frame": min(frames) if frames else "",
                "end_frame": max(frames) if frames else "",
                "unique_predicted_ids": ",".join(sorted(set(preds))),
                "identity_switches": switches,
                "per_identity_continuity": round(1.0 - switches / max(len(preds) - 1, 1), 6),
            }
        )

    duration_seconds = 0.0
    if all_frames and fps > 0:
        duration_seconds = (max(all_frames) - min(all_frames) + 1) / fps
    duration_hours = duration_seconds / 3600.0
    return {
        "identity_rows": identity_rows,
        "identity_switches": total_switches,
        "sequence_duration_seconds": round(duration_seconds, 6),
        "identity_switches_per_hour": round(total_switches / max(duration_hours, 1e-12), 6),
        "per_day_identity_continuity": round(
            sum(row["per_identity_continuity"] for row in identity_rows) / max(len(identity_rows), 1),
            6,
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(output: Path, summary: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.4f}"

    lines = [
        "# Video-level identity maintenance evaluation",
        "",
        "This report converts frame/crop-level identity outputs into video-level",
        "identity-maintenance metrics. It evaluates whether a fish keeps the same",
        "identity across a tracklet and over time, rather than only whether one crop",
        "has the right nearest neighbor.",
        "",
        "## Summary",
        "",
        f"- Results: `{summary['results']}`",
        f"- Prediction mode: `{summary['prediction_mode']}`",
        f"- FPS: {summary['fps']}",
        f"- Instances: {summary['instances']}",
        f"- Tracklets: {summary['tracklets']}",
        f"- IDF1: {summary['idf1']:.4f}",
        f"- ID precision: {summary['id_precision']:.4f}",
        f"- ID recall: {summary['id_recall']:.4f}",
        f"- Identity switches: {summary['identity_switches']}",
        f"- Identity switches/hour: {summary['identity_switches_per_hour']:.4f}",
        f"- Per-day identity continuity: {summary['per_day_identity_continuity']:.4f}",
        f"- Tracklet majority accuracy: {summary['tracklet_majority_accuracy']:.4f}",
        f"- Pure tracklet rate: {summary['pure_tracklet_rate']:.4f}",
        f"- Observation review burden: {summary['review_required_observation_rate']:.4f}",
        f"- Tracklet review burden: {summary['tracklet_review_rate']:.4f}",
        f"- New identity discovery purity: {fmt(summary.get('new_identity_discovery_purity'))}",
        f"- New identity discovery recall: {fmt(summary.get('new_identity_discovery_recall'))}",
        f"- Tracklet new identity discovery purity: {fmt(summary.get('new_identity_discovery_tracklet_purity'))}",
        f"- Tracklet new identity discovery recall: {fmt(summary.get('new_identity_discovery_tracklet_recall'))}",
        "",
        "## Interpretation",
        "",
        "- `IDF1` penalizes wrong identity assignments and missed/unknown assignments.",
        "- `identity_switches/hour` captures temporal instability of the same fish ID.",
        "- `tracklet_majority_accuracy` checks whether each video-level tracklet is assigned to the correct individual.",
        "- `new identity discovery purity` measures whether review/unknown candidates are truly new identities when an event protocol is supplied.",
        "- Review-required observations are treated as non-automatic decisions for the maintenance metrics.",
        "",
    ]
    (output / "video_identity_maintenance_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_video_identity_maintenance(
    results: str | Path,
    output: str | Path,
    prediction_mode: str = "tracklet",
    fps: float = 12.0,
    event_protocol: str | Path | None = None,
) -> dict[str, Any]:
    results = Path(results)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    instances = _load_instances(results)
    event_sets = _load_event_protocol(event_protocol)
    observation_metrics, decisions = _evaluate_observations(instances, prediction_mode, event_sets)
    tracklet_decisions, tracklet_metrics = _tracklet_rows(decisions)
    switch_metrics = _identity_switch_metrics(decisions, fps=fps)

    _write_csv(output / "video_identity_observation_decisions.csv", decisions)
    _write_csv(output / "video_identity_tracklet_decisions.csv", tracklet_decisions)
    _write_csv(output / "video_identity_per_fish_continuity.csv", switch_metrics["identity_rows"])

    summary = {
        "results": str(results),
        "output": str(output),
        "prediction_mode": prediction_mode,
        "fps": fps,
        **observation_metrics,
        **tracklet_metrics,
        "identity_switches": switch_metrics["identity_switches"],
        "sequence_duration_seconds": switch_metrics["sequence_duration_seconds"],
        "identity_switches_per_hour": switch_metrics["identity_switches_per_hour"],
        "per_day_identity_continuity": switch_metrics["per_day_identity_continuity"],
        "event_protocol": str(event_protocol) if event_protocol else None,
    }
    write_json(output / "video_identity_maintenance_summary.json", summary)
    write_json(output / "video_identity_per_fish_continuity.json", {"identities": switch_metrics["identity_rows"]})
    _write_report(output, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/tracklet_identity_posteriors/results"))
    parser.add_argument("--output", default=str(ROOT / "outputs/video_identity_maintenance_eval"))
    parser.add_argument("--prediction-mode", choices=["tracklet", "bayesian", "raw"], default="tracklet")
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--event-protocol", default=None)
    args = parser.parse_args()
    summary = evaluate_video_identity_maintenance(
        results=args.results,
        output=args.output,
        prediction_mode=args.prediction_mode,
        fps=args.fps,
        event_protocol=args.event_protocol,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

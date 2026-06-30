from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bbox(inst: dict[str, Any]) -> list[float]:
    raw = inst.get("bbox_xyxy") or inst.get("bbox") or []
    if len(raw) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    x1, y1, x2, y2 = [_as_float(v) for v in raw]
    if x2 <= x1:
        x2 = x1 + 1.0
    if y2 <= y1:
        y2 = y1 + 1.0
    return [x1, y1, x2, y2]


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / max(area_a + area_b - inter, 1e-6)


def center_distance(a: list[float], b: list[float]) -> float:
    ax = (a[0] + a[2]) * 0.5
    ay = (a[1] + a[3]) * 0.5
    bx = (b[0] + b[2]) * 0.5
    by = (b[1] + b[3]) * 0.5
    return math.hypot(ax - bx, ay - by)


def _posterior_from_topk(inst: dict[str, Any]) -> list[dict[str, Any]]:
    topk = inst.get("topk") or []
    scores = [(str(row.get("fish_id", "")), max(_as_float(row.get("score")), 0.0)) for row in topk]
    scores = [(fish_id, score) for fish_id, score in scores if fish_id]
    total = sum(score for _, score in scores)
    if total <= 0:
        return []
    return [
        {"fish_id": fish_id, "posterior": round(score / total, 8), "visual_score": round(score, 6)}
        for fish_id, score in scores
    ]


def instance_posterior(inst: dict[str, Any]) -> list[dict[str, Any]]:
    posterior = inst.get("bayesian_posterior") or inst.get("conformal_posterior") or []
    if posterior:
        return posterior
    return _posterior_from_topk(inst)


@dataclass
class TrackletState:
    tracklet_id: str
    camera_id: str
    last_frame: int
    last_bbox: list[float]
    records: list[dict[str, Any]] = field(default_factory=list)


def flatten_result_payloads(payloads: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for result_file, payload in payloads:
        image = payload.get("image", "")
        frame_id = int(payload.get("frame_id", 0) or 0)
        for idx, inst in enumerate(payload.get("instances", [])):
            row = dict(inst)
            row["_result_file"] = result_file
            row["_image"] = row.get("image") or image
            row["_frame_id"] = int(row.get("frame_id", frame_id) or 0)
            row["_instance_id"] = str(row.get("instance_id", idx))
            row["_camera_id"] = str(row.get("camera_id") or payload.get("camera_id") or "c1")
            row["_bbox_xyxy"] = _bbox(row)
            records.append(row)
    return sorted(records, key=lambda r: (r["_camera_id"], r["_frame_id"], r["_instance_id"]))


def assign_tracklets(
    records: list[dict[str, Any]],
    mode: str = "auto",
    iou_threshold: float = 0.10,
    max_center_distance: float = 140.0,
    max_frame_gap: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    if mode not in {"auto", "explicit", "spatial", "identity"}:
        raise ValueError(f"Unsupported tracklet grouping mode: {mode}")

    if mode in {"auto", "explicit"} and any(str(r.get("tracklet_id", "")).strip() for r in records):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in records:
            raw = str(row.get("tracklet_id", "")).strip()
            if not raw:
                raw = f"frame{row['_frame_id']:06d}_inst{row['_instance_id']}"
            tid = f"{row['_camera_id']}_{raw}"
            row["_assigned_tracklet_id"] = tid
            groups[tid].append(row)
        return dict(groups)

    if mode == "identity":
        groups = defaultdict(list)
        for row in records:
            fish_id = str(row.get("bayesian_top_id") or row.get("predicted_id") or "UNKNOWN")
            tid = f"{row['_camera_id']}_{fish_id}"
            row["_assigned_tracklet_id"] = tid
            groups[tid].append(row)
        return dict(groups)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    active: dict[str, list[TrackletState]] = defaultdict(list)
    counters: Counter[str] = Counter()
    by_frame: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_frame[(row["_camera_id"], row["_frame_id"])].append(row)

    for camera_id, frame_id in sorted(by_frame.keys()):
        frame_rows = sorted(by_frame[(camera_id, frame_id)], key=lambda r: (r["_bbox_xyxy"][0], r["_bbox_xyxy"][1]))
        candidates = [t for t in active[camera_id] if frame_id - t.last_frame <= max_frame_gap]
        used: set[str] = set()
        for row in frame_rows:
            bbox = row["_bbox_xyxy"]
            best_state: TrackletState | None = None
            best_score = -1.0
            for state in candidates:
                if state.tracklet_id in used:
                    continue
                iou = bbox_iou(bbox, state.last_bbox)
                dist = center_distance(bbox, state.last_bbox)
                distance_score = max(0.0, 1.0 - dist / max(max_center_distance, 1e-6))
                score = iou + 0.35 * distance_score
                if (iou >= iou_threshold or dist <= max_center_distance) and score > best_score:
                    best_state = state
                    best_score = score
            if best_state is None:
                counters[camera_id] += 1
                tid = f"{camera_id}_T{counters[camera_id]:03d}"
                best_state = TrackletState(tid, camera_id, frame_id, bbox)
                active[camera_id].append(best_state)
            best_state.last_frame = frame_id
            best_state.last_bbox = bbox
            best_state.records.append(row)
            row["_assigned_tracklet_id"] = best_state.tracklet_id
            used.add(best_state.tracklet_id)
            groups[best_state.tracklet_id].append(row)
    return dict(groups)


def aggregate_tracklet(
    tracklet_id: str,
    records: list[dict[str, Any]],
    auto_accept_posterior: float = 0.92,
    min_margin: float = 0.20,
    min_observations: int = 2,
    max_switches: int = 0,
) -> dict[str, Any]:
    evidence: dict[str, float] = defaultdict(float)
    eps = 1e-9
    per_frame_top = []
    action_counts: Counter[str] = Counter()
    for row in records:
        posterior = instance_posterior(row)
        if posterior:
            per_frame_top.append(str(posterior[0].get("fish_id", "UNKNOWN")))
        else:
            per_frame_top.append("UNKNOWN")
        for item in posterior:
            fish_id = str(item.get("fish_id", "")).strip()
            if not fish_id:
                continue
            evidence[fish_id] += math.log(max(_as_float(item.get("posterior")), eps))
        action_counts[str(row.get("bayesian_action") or row.get("reid_status") or "observation")] += 1

    posterior_rows = []
    if evidence:
        max_log = max(evidence.values())
        denom = sum(math.exp(value - max_log) for value in evidence.values())
        for fish_id, value in evidence.items():
            posterior_rows.append(
                {
                    "fish_id": fish_id,
                    "posterior": round(math.exp(value - max_log) / max(denom, eps), 8),
                    "log_evidence": round(value, 6),
                }
            )
        posterior_rows.sort(key=lambda row: row["posterior"], reverse=True)

    best = posterior_rows[0] if posterior_rows else {"fish_id": "UNKNOWN", "posterior": 0.0}
    second = posterior_rows[1] if len(posterior_rows) > 1 else {"fish_id": "UNKNOWN", "posterior": 0.0}
    margin = float(best["posterior"]) - float(second["posterior"])
    switch_count = sum(1 for a, b in zip(per_frame_top, per_frame_top[1:]) if a != b)
    frames = [int(row["_frame_id"]) for row in records]
    camera_id = str(records[0]["_camera_id"]) if records else ""

    if len(records) < min_observations:
        action = "tracklet_manual_review"
        reason = "too_few_observations"
    elif switch_count > max_switches:
        action = "tracklet_manual_review"
        reason = "identity_switch_within_tracklet"
    elif float(best["posterior"]) >= auto_accept_posterior and margin >= min_margin:
        action = "tracklet_auto_accept"
        reason = "stable_tracklet_posterior"
    else:
        action = "tracklet_manual_review"
        reason = "ambiguous_tracklet_posterior"

    return {
        "tracklet_id": tracklet_id,
        "camera_id": camera_id,
        "start_frame": min(frames) if frames else None,
        "end_frame": max(frames) if frames else None,
        "observations": len(records),
        "top_id": best["fish_id"],
        "top_posterior": round(float(best["posterior"]), 8),
        "second_id": second["fish_id"],
        "second_posterior": round(float(second["posterior"]), 8),
        "posterior_margin": round(margin, 8),
        "identity_switch_count": switch_count,
        "per_frame_top_ids": per_frame_top,
        "action": action,
        "reason": reason,
        "review_required": action != "tracklet_auto_accept",
        "action_counts": dict(action_counts),
        "posterior": posterior_rows,
    }

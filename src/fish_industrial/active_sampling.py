from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np

from .utils import read_json, write_json


TRAIT_NAMES = [
    "total_length_cm",
    "body_length_cm",
    "body_height_cm",
    "caudal_peduncle_length_cm",
    "caudal_peduncle_height_cm",
    "eye_diameter_cm",
    "width_cm",
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_profiles(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    payload = read_json(path)
    profiles: dict[str, dict[str, Any]] = {}
    for item in payload.get("profiles", []):
        fish_id = str(item.get("reid_id") or item.get("fish_id") or "").strip()
        if fish_id:
            profiles[fish_id] = item
    return profiles


def _profile_trait(profile: dict[str, Any], trait: str) -> tuple[float, float] | None:
    mean = profile.get(f"{trait}_mean")
    std = profile.get(f"{trait}_std")
    if mean is None:
        return None
    mean_f = _safe_float(mean)
    std_f = max(_safe_float(std, 0.05), 0.05)
    return mean_f, std_f


def _morphometric_overlap(profile_a: dict[str, Any], profile_b: dict[str, Any]) -> float:
    zs = []
    for trait in TRAIT_NAMES:
        a = _profile_trait(profile_a, trait)
        b = _profile_trait(profile_b, trait)
        if a is None or b is None:
            continue
        mean_a, std_a = a
        mean_b, std_b = b
        denom = math.sqrt(std_a * std_a + std_b * std_b)
        zs.append(abs(mean_a - mean_b) / max(denom, 1e-6))
    if not zs:
        return 0.0
    # High value means morphometrics are not enough to separate the pair.
    return float(math.exp(-sum(zs) / len(zs)))


def _profile_data_gap(profile: dict[str, Any]) -> float:
    observations = _safe_float(profile.get("observations"))
    cameras = profile.get("cameras") or []
    min_score = _safe_float(profile.get("min_reid_score"), 1.0)
    obs_gap = max(0.0, 1.0 - min(observations, 20.0) / 20.0)
    cam_gap = max(0.0, 1.0 - min(len(cameras), 3) / 3.0)
    score_gap = max(0.0, 0.9 - min_score) / 0.9
    return max(0.0, min(1.0, 0.45 * obs_gap + 0.35 * cam_gap + 0.20 * score_gap))


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))  # type: ignore[return-value]


def _iter_result_instances(results_dir: str | Path | None):
    if not results_dir:
        return
    results_dir = Path(results_dir)
    if not results_dir.exists():
        return
    for path in sorted(results_dir.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            yield inst


def _topk_ambiguity(results_dir: str | Path | None) -> dict[tuple[str, str], dict[str, float]]:
    evidence: dict[tuple[str, str], dict[str, float]] = {}
    for inst in _iter_result_instances(results_dir):
        topk = inst.get("topk") or []
        if len(topk) < 2:
            continue
        top_id = str(topk[0].get("fish_id", "")).strip()
        top_score = _safe_float(topk[0].get("score"))
        if not top_id or top_id == "UNKNOWN" or top_score <= 0:
            continue
        for cand in topk[1:4]:
            cand_id = str(cand.get("fish_id", "")).strip()
            cand_score = _safe_float(cand.get("score"))
            if not cand_id or cand_id == "UNKNOWN" or cand_id == top_id:
                continue
            gap = max(0.0, top_score - cand_score)
            closeness = max(0.0, 1.0 - gap / 0.35)
            key = _pair_key(top_id, cand_id)
            item = evidence.setdefault(key, {"events": 0.0, "weighted_closeness": 0.0, "max_closeness": 0.0})
            item["events"] += 1.0
            item["weighted_closeness"] += closeness
            item["max_closeness"] = max(item["max_closeness"], closeness)
    for item in evidence.values():
        events = max(item["events"], 1.0)
        item["mean_closeness"] = item["weighted_closeness"] / events
        item["ambiguity"] = max(item["mean_closeness"], min(1.0, item["events"] / 20.0) * item["max_closeness"])
    return evidence


def _tracklet_ambiguity(tracklet_csv: str | Path | None) -> dict[tuple[str, str], dict[str, float]]:
    if not tracklet_csv or not Path(tracklet_csv).exists():
        return {}
    evidence: dict[tuple[str, str], dict[str, float]] = {}
    with Path(tracklet_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            top_id = str(row.get("top_id", "")).strip()
            second_id = str(row.get("second_id", "")).strip()
            if not top_id or not second_id or second_id.lower() == "nan" or top_id == second_id:
                continue
            margin = _safe_float(row.get("posterior_margin"), 1.0)
            switches = _safe_float(row.get("identity_switch_count"), 0.0)
            observations = _safe_float(row.get("observations"), 1.0)
            ambiguity = max(0.0, 1.0 - margin) + min(1.0, switches / max(observations, 1.0))
            key = _pair_key(top_id, second_id)
            item = evidence.setdefault(key, {"events": 0.0, "ambiguity": 0.0, "switches": 0.0})
            item["events"] += 1.0
            item["ambiguity"] = max(item["ambiguity"], ambiguity)
            item["switches"] += switches
    return evidence


def _recommended_actions(row: dict[str, Any]) -> list[str]:
    actions = []
    if row["visual_similarity"] >= 0.85:
        actions.append("collect_high_resolution_side_view_tracklets")
    if row["morphometric_overlap"] >= 0.60:
        actions.append("add_precise_length_width_measurement")
    if row["topk_ambiguity"] >= 0.25 or row["tracklet_ambiguity"] >= 0.10:
        actions.append("manual_confirm_recent_tracklets")
    if row["data_gap"] >= 0.25:
        actions.append("add_reference_crops_for_underrepresented_identity")
    if not actions:
        actions.append("monitor_only")
    return actions


def _view_request(row: dict[str, Any]) -> str:
    if row["visual_similarity"] >= 0.85 and row["morphometric_overlap"] >= 0.50:
        return "left/right side views, close texture around flank spots, low-glare frames"
    if row["data_gap"] >= 0.25:
        return "balanced camera views and at least 10 clean reference crops per identity"
    if row["tracklet_ambiguity"] >= 0.10:
        return "continuous tracklets through crossing/occlusion events"
    return "routine side-view refresh"


def build_active_sampling_plan(
    gallery: str | Path,
    output: str | Path,
    profiles: str | Path | None = None,
    results_dir: str | Path | None = None,
    tracklet_csv: str | Path | None = None,
    max_pairs: int = 12,
) -> dict[str, Any]:
    gallery_payload = read_json(gallery)
    fish_ids = [str(x) for x in gallery_payload.get("fish_ids", [])]
    features = np.asarray(gallery_payload.get("features", []), dtype="float32")
    if len(fish_ids) != len(features) or not fish_ids:
        raise ValueError(f"Invalid gallery file: {gallery}")
    norms = np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)
    features = features / norms

    profile_map = _load_profiles(profiles)
    topk_map = _topk_ambiguity(results_dir)
    tracklet_map = _tracklet_ambiguity(tracklet_csv)

    rows = []
    for i, j in itertools.combinations(range(len(fish_ids)), 2):
        a, b = fish_ids[i], fish_ids[j]
        key = _pair_key(a, b)
        visual_similarity = float(np.dot(features[i], features[j]))
        profile_a = profile_map.get(a, {})
        profile_b = profile_map.get(b, {})
        morph_overlap = _morphometric_overlap(profile_a, profile_b) if profile_a and profile_b else 0.0
        data_gap = max(_profile_data_gap(profile_a), _profile_data_gap(profile_b)) if profile_a and profile_b else 0.0
        topk_ambiguity = topk_map.get(key, {}).get("ambiguity", 0.0)
        tracklet_ambiguity = tracklet_map.get(key, {}).get("ambiguity", 0.0)
        risk = (
            0.42 * max(0.0, min(1.0, visual_similarity))
            + 0.22 * morph_overlap
            + 0.22 * topk_ambiguity
            + 0.09 * tracklet_ambiguity
            + 0.05 * data_gap
        )
        row = {
            "fish_a": a,
            "fish_b": b,
            "risk_score": round(float(risk), 6),
            "visual_similarity": round(float(visual_similarity), 6),
            "morphometric_overlap": round(float(morph_overlap), 6),
            "topk_ambiguity": round(float(topk_ambiguity), 6),
            "tracklet_ambiguity": round(float(tracklet_ambiguity), 6),
            "data_gap": round(float(data_gap), 6),
            "topk_events": int(topk_map.get(key, {}).get("events", 0)),
            "tracklet_events": int(tracklet_map.get(key, {}).get("events", 0)),
        }
        row["actions"] = _recommended_actions(row)
        row["requested_views"] = _view_request(row)
        rows.append(row)

    rows.sort(key=lambda x: x["risk_score"], reverse=True)
    selected = rows[: max(1, max_pairs)]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "active_sampling_plan.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = [
            "rank",
            "fish_a",
            "fish_b",
            "risk_score",
            "visual_similarity",
            "morphometric_overlap",
            "topk_ambiguity",
            "tracklet_ambiguity",
            "data_gap",
            "topk_events",
            "tracklet_events",
            "actions",
            "requested_views",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(selected, start=1):
            writer.writerow({**row, "rank": rank, "actions": ";".join(row["actions"])})

    report = {
        "gallery": str(gallery),
        "profiles": str(profiles) if profiles else None,
        "results_dir": str(results_dir) if results_dir else None,
        "tracklet_csv": str(tracklet_csv) if tracklet_csv else None,
        "identities": len(fish_ids),
        "candidate_pairs": len(rows),
        "selected_pairs": len(selected),
        "top_pairs": selected,
        "weights": {
            "visual_similarity": 0.42,
            "morphometric_overlap": 0.22,
            "topk_ambiguity": 0.22,
            "tracklet_ambiguity": 0.09,
            "data_gap": 0.05,
        },
        "outputs": {
            "csv": str(csv_path),
            "json": str(output / "active_sampling_plan.json"),
            "markdown": str(output / "active_sampling_report.md"),
        },
    }
    write_json(output / "active_sampling_plan.json", report)
    _write_markdown(output / "active_sampling_report.md", report)
    return report


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Confusion-driven active sampling plan",
        "",
        "This report converts identity-pair risk into concrete data-collection and review actions.",
        "It is an engineering bridge from persistent confusion analysis to active sensing.",
        "",
        "| Rank | Pair | Risk | Visual sim. | Morph overlap | Top-k amb. | Tracklet amb. | Action |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(report["top_pairs"], start=1):
        lines.append(
            f"| {rank} | {row['fish_a']}--{row['fish_b']} | {row['risk_score']:.3f} | "
            f"{row['visual_similarity']:.3f} | {row['morphometric_overlap']:.3f} | "
            f"{row['topk_ambiguity']:.3f} | {row['tracklet_ambiguity']:.3f} | "
            f"{'; '.join(row['actions'])} |"
        )
    lines.extend(
        [
            "",
            "## Collection guidance",
            "",
        ]
    )
    for rank, row in enumerate(report["top_pairs"], start=1):
        lines.append(f"{rank}. `{row['fish_a']}--{row['fish_b']}`: {row['requested_views']}.")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This plan prioritizes data collection and manual review. It is not a claim that",
            "a pair is mislabeled; it identifies where additional evidence should reduce",
            "future identity uncertainty.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")

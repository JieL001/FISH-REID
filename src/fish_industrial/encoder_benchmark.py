from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .feature_encoders import build_encoder
from .utils import crop_xyxy, list_images, read_json, write_json


def safe_encoder_name(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in name)
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_") or "encoder"


def _l2_normalize(feature: np.ndarray) -> np.ndarray:
    feature = feature.astype("float32").reshape(-1)
    norm = float(np.linalg.norm(feature))
    return feature / max(norm, 1e-6)


def _default_holdout_ids(dataset: Path, holdout_count: int) -> list[str]:
    manifest_path = dataset / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        demo_id = manifest.get("new_id_for_open_set_demo")
        if demo_id:
            return [str(demo_id)]
    ids = sorted(p.name for p in (dataset / "reference_crops").iterdir() if p.is_dir())
    return ids[-holdout_count:]


def _build_prototypes(
    reference_root: Path,
    encoder_name: str,
    known_ids: list[str],
    max_reference_per_id: int,
) -> tuple[list[str], np.ndarray, dict[str, int]]:
    encoder = build_encoder(encoder_name)
    fish_ids = []
    prototypes = []
    counts: dict[str, int] = {}
    for fish_id in known_ids:
        fish_dir = reference_root / fish_id
        if not fish_dir.exists():
            continue
        features = []
        for crop_path in list_images(fish_dir)[:max_reference_per_id]:
            image = cv2.imread(str(crop_path))
            if image is None:
                continue
            features.append(encoder.extract(image))
        if not features:
            continue
        proto = _l2_normalize(np.mean(np.stack(features, axis=0), axis=0))
        fish_ids.append(fish_id)
        prototypes.append(proto)
        counts[fish_id] = len(features)
    if not prototypes:
        raise RuntimeError(f"No reference features found for encoder={encoder_name} under {reference_root}")
    return fish_ids, np.stack(prototypes, axis=0), counts


def _iter_dataset_instances(dataset: Path):
    for anno_path in sorted((dataset / "annotations").glob("*.json")):
        payload = read_json(anno_path)
        image_name = payload.get("image") or f"{anno_path.stem}.jpg"
        image_path = dataset / "images" / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        for idx, inst in enumerate(payload.get("instances", [])):
            fish_id = str(inst.get("fish_id") or inst.get("source_fish_id") or "").strip()
            if not fish_id:
                continue
            crop = crop_xyxy(image, inst.get("bbox_xyxy", [0, 0, image.shape[1], image.shape[0]]))
            yield {
                "image": image_name,
                "frame_id": int(inst.get("frame_id", payload.get("frame_id", 0)) or 0),
                "instance_id": int(inst.get("instance_id", idx) or 0),
                "camera_id": inst.get("camera_id", payload.get("camera_id", "")),
                "fish_id": fish_id,
                "crop": crop,
            }


def _auc_known_vs_unknown(scores: list[float], labels_known: list[int]) -> float | None:
    known = [s for s, y in zip(scores, labels_known) if y == 1]
    unknown = [s for s, y in zip(scores, labels_known) if y == 0]
    if not known or not unknown:
        return None
    wins = 0.0
    total = 0
    for a in known:
        for b in unknown:
            total += 1
            if a > b:
                wins += 1.0
            elif a == b:
                wins += 0.5
    return round(wins / max(total, 1), 6)


def evaluate_encoder_dataset(
    dataset: str | Path,
    encoder_name: str,
    output: str | Path,
    holdout_ids: list[str] | None = None,
    holdout_count: int = 1,
    threshold: float = 0.82,
    max_reference_per_id: int = 20,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    encoder_slug = safe_encoder_name(encoder_name)

    all_ids = sorted(p.name for p in (dataset / "reference_crops").iterdir() if p.is_dir())
    holdout_ids = holdout_ids or _default_holdout_ids(dataset, holdout_count)
    holdout_ids = [str(x) for x in holdout_ids]
    known_ids = [x for x in all_ids if x not in set(holdout_ids)]
    fish_ids, prototypes, counts = _build_prototypes(
        reference_root=dataset / "reference_crops",
        encoder_name=encoder_name,
        known_ids=known_ids,
        max_reference_per_id=max_reference_per_id,
    )

    encoder = build_encoder(encoder_name)
    rows = []
    metrics = {
        "instances": 0,
        "known_instances": 0,
        "unknown_instances": 0,
        "known_correct": 0,
        "known_false_unknown": 0,
        "known_wrong_identity": 0,
        "unknown_correctly_rejected": 0,
        "unknown_false_accept": 0,
    }
    scores_for_auc: list[float] = []
    labels_for_auc: list[int] = []

    for inst in _iter_dataset_instances(dataset):
        feat = encoder.extract(inst["crop"])
        sims = prototypes @ feat
        order = np.argsort(-sims)
        best_idx = int(order[0])
        best_id = fish_ids[best_idx]
        best_score = float(sims[best_idx])
        predicted = best_id if best_score >= threshold else "UNKNOWN"
        source_id = inst["fish_id"]
        is_known = source_id in known_ids
        metrics["instances"] += 1
        metrics["known_instances" if is_known else "unknown_instances"] += 1
        scores_for_auc.append(best_score)
        labels_for_auc.append(1 if is_known else 0)
        if is_known:
            if predicted == source_id:
                metrics["known_correct"] += 1
                decision = "known_correct"
            elif predicted == "UNKNOWN":
                metrics["known_false_unknown"] += 1
                decision = "known_false_unknown"
            else:
                metrics["known_wrong_identity"] += 1
                decision = "known_wrong_identity"
        else:
            if predicted == "UNKNOWN":
                metrics["unknown_correctly_rejected"] += 1
                decision = "unknown_correctly_rejected"
            else:
                metrics["unknown_false_accept"] += 1
                decision = "unknown_false_accept"
        second = fish_ids[int(order[1])] if len(order) > 1 else ""
        second_score = float(sims[int(order[1])]) if len(order) > 1 else 0.0
        rows.append(
            {
                "image": inst["image"],
                "frame_id": inst["frame_id"],
                "instance_id": inst["instance_id"],
                "camera_id": inst["camera_id"],
                "source_id": source_id,
                "known_or_holdout": "known" if is_known else "holdout_unknown",
                "predicted_id": predicted,
                "top_id": best_id,
                "top_score": round(best_score, 6),
                "second_id": second,
                "second_score": round(second_score, 6),
                "decision": decision,
            }
        )

    known_total = max(metrics["known_instances"], 1)
    unknown_total = max(metrics["unknown_instances"], 1)
    metrics["known_rank1_accuracy"] = round(metrics["known_correct"] / known_total, 6)
    metrics["known_false_unknown_rate"] = round(metrics["known_false_unknown"] / known_total, 6)
    metrics["known_wrong_identity_rate"] = round(metrics["known_wrong_identity"] / known_total, 6)
    metrics["unknown_recall"] = round(metrics["unknown_correctly_rejected"] / unknown_total, 6)
    metrics["unknown_false_accept_rate"] = round(metrics["unknown_false_accept"] / unknown_total, 6)
    metrics["operational_accuracy"] = round(
        (metrics["known_correct"] + metrics["unknown_correctly_rejected"]) / max(metrics["instances"], 1),
        6,
    )
    metrics["score_auc_known_vs_unknown"] = _auc_known_vs_unknown(scores_for_auc, labels_for_auc)
    metrics["known_score_mean"] = round(float(np.mean([s for s, y in zip(scores_for_auc, labels_for_auc) if y])), 6)
    metrics["unknown_score_mean"] = round(float(np.mean([s for s, y in zip(scores_for_auc, labels_for_auc) if not y])), 6)

    decision_csv = output / f"{encoder_slug}_open_set_decisions.csv"
    with decision_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "dataset": str(dataset),
        "encoder": encoder_name,
        "threshold": threshold,
        "all_ids": all_ids,
        "known_ids": fish_ids,
        "holdout_ids": holdout_ids,
        "samples_per_known_identity": counts,
        "metrics": metrics,
        "decision_csv": str(decision_csv),
    }
    write_json(output / f"{encoder_slug}_open_set_report.json", report)
    return report


def write_encoder_benchmark_report(path: str | Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Encoder open-set benchmark",
        "",
        "This benchmark compares identity encoders under the same open-set holdout protocol.",
        "It is intended to make CLIP-style embeddings replaceable by domain texture or future DINO/MAE encoders.",
        f"Decision threshold: `{summary.get('threshold')}`.",
        "",
        "| Input | Encoder | Known R1 | Unknown recall | False accept | Operational acc. | AUROC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["comparisons"]:
        m = row["metrics"]
        lines.append(
            f"| {row['input']} | {row['encoder']} | {m['known_rank1_accuracy']:.4f} | "
            f"{m['unknown_recall']:.4f} | {m['unknown_false_accept_rate']:.4f} | "
            f"{m['operational_accuracy']:.4f} | {m['score_auc_known_vs_unknown']} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "`hsv` and `color_texture` are lightweight local baselines. `dinov2_vits14` is",
            "available through the encoder interface when the required PyTorch Hub weights",
            "are installed or can be downloaded. `fish_ssl:<checkpoint>` evaluates the",
            "local fish-domain masked-reconstruction encoder. Because different encoders",
            "produce different similarity score scales, unknown-rejection thresholds must",
            "be calibrated per encoder before real deployment. Results should be",
            "interpreted as protocol checks unless run on the target production dataset.",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")

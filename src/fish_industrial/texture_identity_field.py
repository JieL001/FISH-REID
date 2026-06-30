from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import list_images, read_json, write_json


DEFAULT_FIELD_SIZE = (64, 128)  # height, width


def canonical_texture_array(image_bgr: np.ndarray, field_size: tuple[int, int] = DEFAULT_FIELD_SIZE) -> np.ndarray:
    height, width = field_size
    image = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype("float32")
    lab[:, :, 0] /= 255.0
    lab[:, :, 1] /= 255.0
    lab[:, :, 2] /= 255.0
    return lab


def _available_ids(dataset: Path) -> list[str]:
    reference_root = dataset / "reference_crops"
    if not reference_root.exists():
        return []
    return sorted(path.name for path in reference_root.iterdir() if path.is_dir())


def _default_holdout_ids(dataset: Path, ids: list[str], count: int) -> list[str]:
    manifest = dataset / "dataset_manifest.json"
    if manifest.exists():
        payload = read_json(manifest)
        demo_id = str(payload.get("new_id_for_open_set_demo") or "").strip()
        if demo_id in ids:
            return [demo_id]
    return ids[-max(count, 1) :]


def build_texture_identity_field(
    dataset: str | Path,
    output: str | Path,
    known_ids: list[str] | None = None,
    field_size: tuple[int, int] = DEFAULT_FIELD_SIZE,
    min_std: float = 0.035,
    max_reference_per_id: int = 30,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference_root = dataset / "reference_crops"
    all_ids = _available_ids(dataset)
    known_ids = [str(x) for x in (known_ids or all_ids)]
    if not known_ids:
        raise RuntimeError(f"No identities found under {reference_root}")

    means = []
    stds = []
    counts = {}
    skipped = {}
    for fish_id in known_ids:
        fish_dir = reference_root / fish_id
        arrays = []
        for crop_path in list_images(fish_dir)[:max_reference_per_id]:
            image = cv2.imread(str(crop_path))
            if image is None:
                skipped[fish_id] = skipped.get(fish_id, 0) + 1
                continue
            arrays.append(canonical_texture_array(image, field_size=field_size))
        if not arrays:
            raise RuntimeError(f"No usable reference crops for identity {fish_id}")
        stack = np.stack(arrays, axis=0).astype("float32")
        means.append(stack.mean(axis=0))
        stds.append(np.maximum(stack.std(axis=0), min_std))
        counts[fish_id] = len(arrays)

    means_arr = np.stack(means, axis=0).astype("float32")
    stds_arr = np.stack(stds, axis=0).astype("float32")
    npz_path = output / "identity_texture_field.npz"
    np.savez_compressed(npz_path, means=means_arr, stds=stds_arr)
    metadata = {
        "dataset": str(dataset),
        "field_file": str(npz_path),
        "field_type": "anatomy_canonical_lab_texture_field",
        "field_size": {"height": field_size[0], "width": field_size[1]},
        "identity_ids": known_ids,
        "samples_per_identity": counts,
        "min_std": min_std,
        "max_reference_per_id": max_reference_per_id,
        "skipped": skipped,
    }
    write_json(output / "identity_texture_field.json", metadata)
    return metadata


@dataclass
class TextureIdentityFieldModel:
    metadata: dict[str, Any]
    means: np.ndarray
    stds: np.ndarray
    temperature: float = 1.0

    @classmethod
    def load(cls, metadata_path: str | Path, temperature: float = 1.0) -> "TextureIdentityFieldModel":
        metadata_path = Path(metadata_path)
        metadata = read_json(metadata_path)
        arrays = np.load(metadata["field_file"])
        return cls(metadata=metadata, means=arrays["means"], stds=arrays["stds"], temperature=temperature)

    @property
    def identity_ids(self) -> list[str]:
        return [str(x) for x in self.metadata["identity_ids"]]

    @property
    def field_size(self) -> tuple[int, int]:
        size = self.metadata["field_size"]
        return int(size["height"]), int(size["width"])

    def score_image(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        query = canonical_texture_array(image_bgr, field_size=self.field_size)
        diff = (query[None, :, :, :] - self.means) / np.maximum(self.stds, 1e-4)
        standardized_mse = np.mean(diff * diff, axis=(1, 2, 3))
        raw_mse = np.mean((query[None, :, :, :] - self.means) ** 2, axis=(1, 2, 3))
        # A score in (0, 1]. A value near 1 means the query is close to the
        # identity field under the field's local uncertainty.
        scores = np.exp(-0.5 * standardized_mse / max(self.temperature, 1e-6))
        rows = []
        for fish_id, score, smse, mse in zip(self.identity_ids, scores, standardized_mse, raw_mse):
            rows.append(
                {
                    "fish_id": fish_id,
                    "score": float(score),
                    "standardized_mse": float(smse),
                    "raw_mse": float(mse),
                }
            )
        rows.sort(key=lambda item: item["score"], reverse=True)
        return rows


def _auc_known_vs_unknown(scores: list[float], known_labels: list[int]) -> float | None:
    known = [s for s, y in zip(scores, known_labels) if y == 1]
    unknown = [s for s, y in zip(scores, known_labels) if y == 0]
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


def evaluate_texture_identity_field(
    dataset: str | Path,
    field_metadata: str | Path,
    output: str | Path,
    holdout_ids: list[str],
    threshold: float = 0.50,
    min_margin: float = 0.0,
    temperature: float = 1.0,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = TextureIdentityFieldModel.load(field_metadata, temperature=temperature)
    holdout_set = set(str(x) for x in holdout_ids)

    rows: list[dict[str, Any]] = []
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
    score_values: list[float] = []
    known_labels: list[int] = []

    for anno_path in sorted((dataset / "annotations").glob("*.json")):
        payload = read_json(anno_path)
        image_name = payload.get("image") or f"{anno_path.stem}.jpg"
        image = cv2.imread(str(dataset / "images" / image_name))
        if image is None:
            continue
        for idx, inst in enumerate(payload.get("instances", [])):
            source_id = str(inst.get("fish_id") or inst.get("source_fish_id") or "").strip()
            if not source_id:
                continue
            scores = model.score_image(image)
            best = scores[0]
            second_score = float(scores[1]["score"]) if len(scores) > 1 else 0.0
            margin = float(best["score"] - second_score)
            predicted = best["fish_id"] if best["score"] >= threshold and margin >= min_margin else "UNKNOWN"
            is_known = source_id not in holdout_set
            metrics["instances"] += 1
            metrics["known_instances" if is_known else "unknown_instances"] += 1
            score_values.append(float(best["score"]))
            known_labels.append(1 if is_known else 0)
            if is_known:
                if predicted == source_id:
                    outcome = "known_correct"
                    metrics["known_correct"] += 1
                elif predicted == "UNKNOWN":
                    outcome = "known_false_unknown"
                    metrics["known_false_unknown"] += 1
                else:
                    outcome = "known_wrong_identity"
                    metrics["known_wrong_identity"] += 1
            else:
                if predicted == "UNKNOWN":
                    outcome = "unknown_correctly_rejected"
                    metrics["unknown_correctly_rejected"] += 1
                else:
                    outcome = "unknown_false_accept"
                    metrics["unknown_false_accept"] += 1
            rows.append(
                {
                    "image": image_name,
                    "frame_id": int(inst.get("frame_id", payload.get("frame_id", 0)) or 0),
                    "instance_id": int(inst.get("instance_id", idx) or 0),
                    "source_id": source_id,
                    "known_or_holdout": "known" if is_known else "holdout_unknown",
                    "predicted_id": predicted,
                    "top_id": best["fish_id"],
                    "top_score": round(float(best["score"]), 8),
                    "second_id": scores[1]["fish_id"] if len(scores) > 1 else "",
                    "second_score": round(second_score, 8),
                    "margin": round(margin, 8),
                    "standardized_mse": round(float(best["standardized_mse"]), 6),
                    "raw_mse": round(float(best["raw_mse"]), 8),
                    "decision": outcome,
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
    metrics["score_auc_known_vs_unknown"] = _auc_known_vs_unknown(score_values, known_labels)
    metrics["known_score_mean"] = round(float(np.mean([s for s, y in zip(score_values, known_labels) if y])), 6)
    metrics["unknown_score_mean"] = round(float(np.mean([s for s, y in zip(score_values, known_labels) if not y])), 6)

    decision_csv = output / "texture_identity_field_decisions.csv"
    with decision_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fields)
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "dataset": str(dataset),
        "field_metadata": str(field_metadata),
        "threshold": threshold,
        "min_margin": min_margin,
        "temperature": temperature,
        "holdout_ids": sorted(holdout_set),
        "metrics": metrics,
        "decision_csv": str(decision_csv),
    }
    write_json(output / "texture_identity_field_eval.json", report)
    return report


def write_texture_identity_field_report(path: str | Path, summary: dict[str, Any]) -> None:
    build = summary["field"]
    evaluation = summary["evaluation"]
    metrics = evaluation["metrics"]
    lines = [
        "# Anatomy-canonicalized texture identity field",
        "",
        "This experiment represents each enrolled fish as a canonical body-surface",
        "texture field rather than as a classifier label or a single embedding.",
        "Each query canonical body map is matched against the identity fields with",
        "a field-wise likelihood-style texture score.",
        "",
        "## Field",
        "",
        f"- Dataset: `{build['dataset']}`",
        f"- Field file: `{build['field_file']}`",
        f"- Identities: `{len(build['identity_ids'])}`",
        f"- Field size: `{build['field_size']['height']} x {build['field_size']['width']}`",
        f"- Samples per identity: `{build['samples_per_identity']}`",
        "",
        "## Open-set holdout metrics",
        "",
        f"- Holdout IDs: `{', '.join(evaluation['holdout_ids'])}`",
        f"- Threshold: `{evaluation['threshold']}`",
        f"- Min margin: `{evaluation['min_margin']}`",
        f"- Known Rank-1: `{metrics['known_rank1_accuracy']}`",
        f"- Unknown recall: `{metrics['unknown_recall']}`",
        f"- Unknown false accept: `{metrics['unknown_false_accept_rate']}`",
        f"- Operational accuracy: `{metrics['operational_accuracy']}`",
        f"- AUROC known-vs-unknown score: `{metrics['score_auc_known_vs_unknown']}`",
        "",
        "## Boundary",
        "",
        "This is a lightweight identity-field prototype. On real data, use richer",
        "segmentation masks, more anatomical landmarks, and calibration data before",
        "making deployment claims.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")

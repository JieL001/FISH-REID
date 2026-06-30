from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.gallery import build_gallery, extract_feature
from fish_industrial.pipeline import JointPipeline
from fish_industrial.utils import list_images, read_json, write_json


def _fish_ids(dataset: Path) -> list[str]:
    reference_root = dataset / "reference_crops"
    return sorted(path.name for path in reference_root.iterdir() if path.is_dir())


def _copy_reference_subset(
    dataset: Path,
    target: Path,
    base_refs_per_id: int,
    augmented_refs_per_id: int,
    augmented_ids: set[str],
    ranked_refs: dict[str, dict[str, list[Path]]],
) -> dict[str, int]:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for fish_id in _fish_ids(dataset):
        dst_dir = target / fish_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        hard_refs = ranked_refs[fish_id]["hard"]
        representative_refs = ranked_refs[fish_id]["representative"]
        if fish_id in augmented_ids:
            # Keep the sparse hard seed, then add representative views to simulate targeted re-imaging.
            selected = hard_refs[: max(1, base_refs_per_id)]
            for path in representative_refs:
                if path not in selected:
                    selected.append(path)
                if len(selected) >= augmented_refs_per_id:
                    break
        else:
            selected = hard_refs[: max(1, base_refs_per_id)]
        for src in selected:
            shutil.copy2(src, dst_dir / src.name)
        counts[fish_id] = len(selected)
    return counts


def _rank_reference_crops(dataset: Path) -> dict[str, dict[str, list[Path]]]:
    """Rank reference crops into hard sparse seeds and representative additions."""
    features_by_id: dict[str, list[tuple[Path, np.ndarray]]] = {}
    centroids: dict[str, np.ndarray] = {}
    for fish_id in _fish_ids(dataset):
        rows = []
        for path in list_images(dataset / "reference_crops" / fish_id):
            image = cv2.imread(str(path))
            if image is None:
                continue
            rows.append((path, extract_feature(image)))
        if not rows:
            raise RuntimeError(f"No readable reference crops for {fish_id}")
        features_by_id[fish_id] = rows
        mat = np.stack([feat for _, feat in rows], axis=0)
        centroid = mat.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-6)
        centroids[fish_id] = centroid

    ranked: dict[str, dict[str, list[Path]]] = {}
    for fish_id, rows in features_by_id.items():
        other_centroids = [centroid for other, centroid in centroids.items() if other != fish_id]
        scored = []
        for path, feat in rows:
            own = float(feat @ centroids[fish_id])
            other = max((float(feat @ centroid) for centroid in other_centroids), default=0.0)
            margin = own - other
            scored.append((path, own, other, margin))
        hard = [path for path, *_ in sorted(scored, key=lambda item: (item[3], item[1], item[0].name))]
        representative = [path for path, *_ in sorted(scored, key=lambda item: (-item[1], -item[3], item[0].name))]
        ranked[fish_id] = {"hard": hard, "representative": representative}
    return ranked


def _load_active_target_ids(active_plan: Path, max_pairs: int, fallback_ids: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    if not active_plan.exists():
        return fallback_ids[:2], []
    payload = read_json(active_plan)
    top_pairs = payload.get("top_pairs", [])[: max(1, max_pairs)]
    target_ids: list[str] = []
    for row in top_pairs:
        for key in ("fish_a", "fish_b"):
            fish_id = str(row.get(key) or "").strip()
            if fish_id and fish_id not in target_ids:
                target_ids.append(fish_id)
    if not target_ids:
        target_ids = fallback_ids[:2]
    return target_ids, top_pairs


def _non_target_control_ids(all_ids: list[str], target_ids: list[str]) -> list[str]:
    non_targets = [fish_id for fish_id in all_ids if fish_id not in set(target_ids)]
    if len(non_targets) >= len(target_ids):
        return non_targets[: len(target_ids)]
    # Small demo cohorts may not have enough non-target IDs; keep the budget size stable.
    out = list(non_targets)
    for fish_id in all_ids:
        if len(out) >= len(target_ids):
            break
        if fish_id not in out:
            out.append(fish_id)
    return out


def _load_instances(results: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            row = dict(inst)
            row["_result_file"] = path.name
            rows.append(row)
    return rows


def _topk_margin(inst: dict[str, Any]) -> float:
    topk = inst.get("topk") or []
    if len(topk) < 2:
        return 0.0
    return round(float(topk[0].get("score", 0.0)) - float(topk[1].get("score", 0.0)), 6)


def _score(inst: dict[str, Any]) -> float:
    try:
        return float(inst.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _evaluate_instances(instances: list[dict[str, Any]], target_ids: set[str], review_margin: float) -> dict[str, Any]:
    total = len(instances)
    correct = 0
    wrong_known = 0
    false_unknown = 0
    review = 0
    margins = []
    scores = []
    target_margins = []
    target_correct = 0
    target_total = 0
    false_pairs: dict[str, int] = {}
    for inst in instances:
        source = str(inst.get("source_fish_id") or "")
        pred = str(inst.get("predicted_id") or "")
        margin = _topk_margin(inst)
        score = _score(inst)
        margins.append(margin)
        scores.append(score)
        if pred == source:
            correct += 1
        elif pred == "UNKNOWN":
            false_unknown += 1
        else:
            wrong_known += 1
            key = f"{source}->{pred}"
            false_pairs[key] = false_pairs.get(key, 0) + 1
        if pred == "UNKNOWN" or margin < review_margin:
            review += 1
        if source in target_ids:
            target_total += 1
            target_margins.append(margin)
            if pred == source:
                target_correct += 1
    margins_sorted = sorted(margins)
    p10_idx = int(0.10 * max(len(margins_sorted) - 1, 0))
    return {
        "instances": total,
        "rank1_accuracy": round(correct / max(total, 1), 6),
        "wrong_known_rate": round(wrong_known / max(total, 1), 6),
        "false_unknown_rate": round(false_unknown / max(total, 1), 6),
        "review_rate": round(review / max(total, 1), 6),
        "mean_score": round(sum(scores) / max(len(scores), 1), 6),
        "mean_margin": round(sum(margins) / max(len(margins), 1), 6),
        "p10_margin": round(margins_sorted[p10_idx], 6) if margins_sorted else None,
        "target_instances": target_total,
        "target_rank1_accuracy": round(target_correct / max(target_total, 1), 6),
        "target_mean_margin": round(sum(target_margins) / max(len(target_margins), 1), 6),
        "false_pairs": false_pairs,
    }


def _run_condition(
    dataset: Path,
    output: Path,
    name: str,
    base_refs_per_id: int,
    augmented_refs_per_id: int,
    augmented_ids: set[str],
    target_ids: set[str],
    ranked_refs: dict[str, dict[str, list[Path]]],
    threshold: float,
    review_margin: float,
) -> dict[str, Any]:
    condition_dir = output / name
    reference_root = condition_dir / "reference_crops"
    model_dir = condition_dir / "models"
    run_dir = condition_dir / "inference"
    model_dir.mkdir(parents=True, exist_ok=True)
    counts = _copy_reference_subset(
        dataset=dataset,
        target=reference_root,
        base_refs_per_id=base_refs_per_id,
        augmented_refs_per_id=augmented_refs_per_id,
        augmented_ids=augmented_ids,
        ranked_refs=ranked_refs,
    )
    gallery = build_gallery(reference_root, threshold=threshold, output=model_dir / "reid_gallery.json")
    pipeline = JointPipeline(
        dataset_dir=dataset,
        gallery_path=model_dir / "reid_gallery.json",
        output_dir=run_dir,
        use_annotation_measurements=True,
        collect_unknown=False,
    )
    inference_summary = pipeline.run()
    instances = _load_instances(run_dir / "results")
    metrics = _evaluate_instances(instances, target_ids=target_ids, review_margin=review_margin)
    return {
        "condition": name,
        "reference_counts": counts,
        "augmented_ids": sorted(augmented_ids),
        "gallery_ids": gallery.fish_ids,
        "threshold": threshold,
        "review_margin": review_margin,
        "inference_summary": inference_summary,
        "metrics": metrics,
    }


def _delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "rank1_accuracy",
        "review_rate",
        "mean_score",
        "mean_margin",
        "p10_margin",
        "target_rank1_accuracy",
        "target_mean_margin",
    ]
    out = {}
    for key in keys:
        a = after.get(key)
        b = before.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            out[f"delta_{key}"] = round(float(a) - float(b), 6)
    return out


def _write_condition_csv(path: Path, summary: dict[str, Any]) -> None:
    fields = [
        "condition",
        "rank1_accuracy",
        "wrong_known_rate",
        "false_unknown_rate",
        "review_rate",
        "mean_score",
        "mean_margin",
        "p10_margin",
        "target_rank1_accuracy",
        "target_mean_margin",
        "augmented_ids",
        "reference_counts",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in summary["conditions"]:
            metrics = item["metrics"]
            writer.writerow(
                {
                    "condition": item["condition"],
                    "rank1_accuracy": metrics["rank1_accuracy"],
                    "wrong_known_rate": metrics["wrong_known_rate"],
                    "false_unknown_rate": metrics["false_unknown_rate"],
                    "review_rate": metrics["review_rate"],
                    "mean_score": metrics["mean_score"],
                    "mean_margin": metrics["mean_margin"],
                    "p10_margin": metrics["p10_margin"],
                    "target_rank1_accuracy": metrics["target_rank1_accuracy"],
                    "target_mean_margin": metrics["target_mean_margin"],
                    "augmented_ids": ";".join(item["augmented_ids"]),
                    "reference_counts": json.dumps(item["reference_counts"], ensure_ascii=False),
                }
            )


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Active sampling closed-loop evaluation",
        "",
        "This is a controlled re-imaging simulation. It starts from a sparse reference",
        "gallery, adds extra reference crops for the identity pairs selected by the",
        "active-sampling plan, and compares the result with a same-budget non-target",
        "control. It does not claim a completed prospective farm trial.",
        "",
        "## Protocol",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Active plan: `{summary['active_plan']}`",
        f"- Selected target IDs: {', '.join(summary['target_ids'])}",
        f"- Control augmented IDs: {', '.join(summary['control_ids'])}",
        f"- Base references per ID: {summary['base_refs_per_id']}",
        f"- Augmented references per selected ID: {summary['augmented_refs_per_id']}",
        "",
        "## Results",
        "",
        "| Condition | Rank-1 | Review rate | Mean margin | P10 margin | Target mean margin |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in summary["conditions"]:
        m = item["metrics"]
        lines.append(
            f"| {item['condition']} | {m['rank1_accuracy']:.3f} | {m['review_rate']:.3f} | "
            f"{m['mean_margin']:.3f} | {m['p10_margin']:.3f} | {m['target_mean_margin']:.3f} |"
        )
    active_delta = summary["active_vs_sparse_delta"]
    control_delta = summary["control_vs_sparse_delta"]
    lines.extend(
        [
            "",
            "## Deltas from sparse gallery",
            "",
            f"- Active mean-margin gain: {active_delta.get('delta_mean_margin')}",
            f"- Active target-margin gain: {active_delta.get('delta_target_mean_margin')}",
            f"- Active review-rate change: {active_delta.get('delta_review_rate')}",
            f"- Control mean-margin gain: {control_delta.get('delta_mean_margin')}",
            f"- Control target-margin gain: {control_delta.get('delta_target_mean_margin')}",
            f"- Control review-rate change: {control_delta.get('delta_review_rate')}",
            "",
            "## Interpretation boundary",
            "",
            "Use this as engineering evidence that a pair-level active sampling policy can",
            "be closed in software: detect ambiguous pairs, request extra reference crops,",
            "rebuild the gallery, and re-evaluate identity stability. Real deployment",
            "benefit still requires a prospective re-imaging study on longer video.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_active_sampling_closed_loop(
    dataset: str | Path,
    active_plan: str | Path,
    output: str | Path,
    base_refs_per_id: int = 1,
    augmented_refs_per_id: int = 8,
    max_pairs: int = 1,
    threshold: float = 0.82,
    review_margin: float = 0.08,
) -> dict[str, Any]:
    dataset = Path(dataset)
    active_plan = Path(active_plan)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    all_ids = _fish_ids(dataset)
    if len(all_ids) < 2:
        raise RuntimeError("Active sampling closed-loop evaluation needs at least two identities.")
    ranked_refs = _rank_reference_crops(dataset)
    target_ids, top_pairs = _load_active_target_ids(active_plan, max_pairs=max_pairs, fallback_ids=all_ids)
    control_ids = _non_target_control_ids(all_ids, target_ids)
    target_set = set(target_ids)
    control_set = set(control_ids)

    sparse = _run_condition(
        dataset=dataset,
        output=output,
        name="sparse_gallery",
        base_refs_per_id=base_refs_per_id,
        augmented_refs_per_id=augmented_refs_per_id,
        augmented_ids=set(),
        target_ids=target_set,
        ranked_refs=ranked_refs,
        threshold=threshold,
        review_margin=review_margin,
    )
    active = _run_condition(
        dataset=dataset,
        output=output,
        name="active_augmented_gallery",
        base_refs_per_id=base_refs_per_id,
        augmented_refs_per_id=augmented_refs_per_id,
        augmented_ids=target_set,
        target_ids=target_set,
        ranked_refs=ranked_refs,
        threshold=threshold,
        review_margin=review_margin,
    )
    control = _run_condition(
        dataset=dataset,
        output=output,
        name="same_budget_non_target_gallery",
        base_refs_per_id=base_refs_per_id,
        augmented_refs_per_id=augmented_refs_per_id,
        augmented_ids=control_set,
        target_ids=target_set,
        ranked_refs=ranked_refs,
        threshold=threshold,
        review_margin=review_margin,
    )

    summary = {
        "dataset": str(dataset),
        "active_plan": str(active_plan),
        "output": str(output),
        "scope_note": (
            "Controlled re-imaging simulation: extra reference crops are drawn from the existing "
            "dataset to test the software loop. The sparse baseline uses deliberately hard "
            "single-reference seeds; this is not a prospective farm intervention."
        ),
        "sparse_seed_strategy": "least representative reference crop per identity",
        "augmentation_strategy": "add representative reference crops for active-plan target IDs",
        "base_refs_per_id": base_refs_per_id,
        "augmented_refs_per_id": augmented_refs_per_id,
        "max_pairs": max_pairs,
        "threshold": threshold,
        "review_margin": review_margin,
        "target_ids": target_ids,
        "control_ids": control_ids,
        "selected_pairs": top_pairs,
        "conditions": [sparse, active, control],
        "active_vs_sparse_delta": _delta(active["metrics"], sparse["metrics"]),
        "control_vs_sparse_delta": _delta(control["metrics"], sparse["metrics"]),
        "outputs": {
            "summary_json": str(output / "active_sampling_closed_loop_summary.json"),
            "conditions_csv": str(output / "active_sampling_closed_loop_conditions.csv"),
            "report": str(output / "active_sampling_closed_loop_report.md"),
        },
    }
    write_json(output / "active_sampling_closed_loop_summary.json", summary)
    _write_condition_csv(output / "active_sampling_closed_loop_conditions.csv", summary)
    _write_report(output / "active_sampling_closed_loop_report.md", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a controlled active-sampling closed loop.")
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--active-plan", default=str(ROOT / "outputs/active_sampling_plan/active_sampling_plan.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/active_sampling_closed_loop_eval"))
    parser.add_argument("--base-refs-per-id", type=int, default=1)
    parser.add_argument("--augmented-refs-per-id", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.82)
    parser.add_argument("--review-margin", type=float, default=0.08)
    args = parser.parse_args()
    report = evaluate_active_sampling_closed_loop(
        dataset=args.dataset,
        active_plan=args.active_plan,
        output=args.output,
        base_refs_per_id=args.base_refs_per_id,
        augmented_refs_per_id=args.augmented_refs_per_id,
        max_pairs=args.max_pairs,
        threshold=args.threshold,
        review_margin=args.review_margin,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

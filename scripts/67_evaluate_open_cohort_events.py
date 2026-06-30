from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fish_industrial.gallery import build_gallery
from fish_industrial.pipeline import JointPipeline
from fish_industrial.utils import read_json, write_json


def _load_script_function(script_name: str, function_name: str):
    script_path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)


train_measurement_calibration = _load_script_function(
    "11_train_measurement_calibration.py", "train_measurement_calibration"
)


def _available_ids(dataset: Path) -> list[str]:
    ref_root = dataset / "reference_crops"
    return sorted(p.name for p in ref_root.iterdir() if p.is_dir())


def _manifest_new_id(dataset: Path, all_ids: list[str]) -> str | None:
    manifest = dataset / "dataset_manifest.json"
    if manifest.exists():
        candidate = str(read_json(manifest).get("new_id_for_open_set_demo") or "").strip()
        if candidate in all_ids:
            return candidate
    return all_ids[-1] if all_ids else None


def _default_retired_id(all_ids: list[str], new_ids: set[str]) -> str:
    candidates = [fish_id for fish_id in all_ids if fish_id not in new_ids]
    if len(candidates) < 2:
        raise ValueError("Need at least two non-new identities to choose a retired demo identity.")
    return candidates[1]


def _prepare_active_reference_root(dataset: Path, active_ids: list[str], output: Path) -> dict[str, int]:
    source = dataset / "reference_crops"
    target = output / "active_reference_crops"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    samples: dict[str, int] = {}
    for fish_id in active_ids:
        src = source / fish_id
        dst = target / fish_id
        shutil.copytree(src, dst)
        samples[fish_id] = len([p for p in dst.iterdir() if p.is_file()])
    return samples


def _load_instances(results: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            row = dict(inst)
            row["_result_file"] = path.name
            rows.append(row)
    return rows


def _score_auc(positive_scores: list[float], negative_scores: list[float]) -> float | None:
    if not positive_scores or not negative_scores:
        return None
    wins = 0.0
    total = 0
    for ps in positive_scores:
        for ns in negative_scores:
            total += 1
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / max(total, 1), 6)


def _evaluate_instances(
    instances: list[dict[str, Any]],
    active_ids: set[str],
    new_ids: set[str],
    retired_ids: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    counters = {
        "active_instances": 0,
        "active_correct": 0,
        "active_false_unknown": 0,
        "active_wrong_identity": 0,
        "new_instances": 0,
        "new_correct_unknown": 0,
        "new_false_accept": 0,
        "retired_instances": 0,
        "retired_correct_review": 0,
        "retired_false_accept": 0,
        "unscored_instances": 0,
    }
    rows: list[dict[str, Any]] = []
    false_accept_pairs: dict[str, int] = {}
    active_scores: list[float] = []
    non_active_scores: list[float] = []

    for inst in instances:
        source = str(inst.get("source_fish_id") or "")
        pred = str(inst.get("predicted_id") or "")
        score = float(inst.get("score") or 0.0)
        if source in active_ids:
            counters["active_instances"] += 1
            active_scores.append(score)
            event_type = "active_known"
            if pred == source:
                outcome = "active_correct"
                system_action = "auto_accept_active_identity"
                counters["active_correct"] += 1
            elif pred == "UNKNOWN":
                outcome = "active_false_unknown"
                system_action = "review_active_identity"
                counters["active_false_unknown"] += 1
            else:
                outcome = "active_wrong_identity"
                system_action = "wrong_active_accept"
                counters["active_wrong_identity"] += 1
                key = f"{source}->{pred}"
                false_accept_pairs[key] = false_accept_pairs.get(key, 0) + 1
        elif source in new_ids:
            counters["new_instances"] += 1
            non_active_scores.append(score)
            event_type = "new_unenrolled"
            if pred == "UNKNOWN":
                outcome = "new_correct_unknown"
                system_action = "route_to_new_identity_enrollment"
                counters["new_correct_unknown"] += 1
            else:
                outcome = "new_false_accept"
                system_action = "wrong_active_accept_for_new_identity"
                counters["new_false_accept"] += 1
                key = f"{source}->{pred}"
                false_accept_pairs[key] = false_accept_pairs.get(key, 0) + 1
        elif source in retired_ids:
            counters["retired_instances"] += 1
            non_active_scores.append(score)
            event_type = "retired_identity"
            if pred == "UNKNOWN":
                outcome = "retired_correct_review"
                system_action = "route_to_retired_identity_review"
                counters["retired_correct_review"] += 1
            else:
                outcome = "retired_false_accept"
                system_action = "wrong_active_accept_for_retired_identity"
                counters["retired_false_accept"] += 1
                key = f"{source}->{pred}"
                false_accept_pairs[key] = false_accept_pairs.get(key, 0) + 1
        else:
            counters["unscored_instances"] += 1
            event_type = "unscored"
            outcome = "unscored_source_id"
            system_action = "ignore_for_event_metric"

        rows.append(
            {
                "image": inst.get("image", ""),
                "frame_id": inst.get("frame_id", ""),
                "instance_id": inst.get("instance_id", ""),
                "source_fish_id": source,
                "predicted_id": pred,
                "score": score,
                "event_type": event_type,
                "outcome": outcome,
                "system_action": system_action,
                "topk_json": json.dumps(inst.get("topk") or [], ensure_ascii=False),
            }
        )

    active_total = counters["active_instances"]
    new_total = counters["new_instances"]
    retired_total = counters["retired_instances"]
    event_total = active_total + new_total + retired_total
    event_correct = (
        counters["active_correct"]
        + counters["new_correct_unknown"]
        + counters["retired_correct_review"]
    )
    metrics = {
        **counters,
        "event_instances": event_total,
        "active_rank1_accuracy": round(counters["active_correct"] / max(active_total, 1), 6),
        "active_false_unknown_rate": round(counters["active_false_unknown"] / max(active_total, 1), 6),
        "active_wrong_identity_rate": round(counters["active_wrong_identity"] / max(active_total, 1), 6),
        "new_unknown_recall": round(counters["new_correct_unknown"] / max(new_total, 1), 6),
        "new_false_accept_rate": round(counters["new_false_accept"] / max(new_total, 1), 6),
        "retired_recall": round(counters["retired_correct_review"] / max(retired_total, 1), 6),
        "retired_false_accept_rate": round(counters["retired_false_accept"] / max(retired_total, 1), 6),
        "open_cohort_operational_accuracy": round(event_correct / max(event_total, 1), 6),
        "score_auc_active_vs_non_active": _score_auc(active_scores, non_active_scores),
        "active_score_mean": round(sum(active_scores) / max(len(active_scores), 1), 6),
        "non_active_score_mean": round(sum(non_active_scores) / max(len(non_active_scores), 1), 6),
        "false_accept_pairs": false_accept_pairs,
    }
    return metrics, rows


def _write_decision_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "image",
        "frame_id",
        "instance_id",
        "source_fish_id",
        "predicted_id",
        "score",
        "event_type",
        "outcome",
        "system_action",
        "topk_json",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(output: Path, protocol: dict[str, Any], metrics: dict[str, Any]) -> None:
    lines = [
        "# Open-cohort event evaluation",
        "",
        "This protocol evaluates a deployment event stream rather than a fixed",
        "closed-set classifier. Active identities remain eligible for automatic",
        "acceptance, new identities must be routed to enrollment, and retired",
        "identities must no longer be accepted as active fish.",
        "",
        "## Protocol",
        "",
        f"- Dataset: `{protocol['dataset']}`",
        f"- Active known IDs: {', '.join(protocol['active_ids'])}",
        f"- New unenrolled IDs: {', '.join(protocol['new_ids'])}",
        f"- Retired IDs: {', '.join(protocol['retired_ids'])}",
        f"- Gallery threshold: {protocol['threshold']}",
        "",
        "## Metrics",
        "",
        f"- Event instances: {metrics['event_instances']}",
        f"- Active Rank-1 accuracy: {metrics['active_rank1_accuracy']:.4f}",
        f"- New-identity unknown recall: {metrics['new_unknown_recall']:.4f}",
        f"- Retired-identity review recall: {metrics['retired_recall']:.4f}",
        f"- Retired false-accept rate: {metrics['retired_false_accept_rate']:.4f}",
        f"- Open-cohort operational accuracy: {metrics['open_cohort_operational_accuracy']:.4f}",
        f"- Score AUROC, active vs non-active: {metrics['score_auc_active_vs_non_active']}",
        "",
        "## Decision semantics",
        "",
        "- `active_known`: accepted only when the predicted ID matches the active source ID.",
        "- `new_unenrolled`: correct when routed to `UNKNOWN` for enrollment.",
        "- `retired_identity`: correct when routed to `UNKNOWN`/review rather than an active ID.",
        "",
    ]
    (output / "open_cohort_event_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_open_cohort_events(
    dataset: str | Path,
    output: str | Path,
    new_ids: list[str] | None = None,
    retired_ids: list[str] | None = None,
    threshold: float = 0.82,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    all_ids = _available_ids(dataset)
    if len(all_ids) < 3:
        raise ValueError("Open-cohort event evaluation needs at least three identities.")
    selected_new = sorted(set(new_ids or [_manifest_new_id(dataset, all_ids)]))
    selected_new = [fish_id for fish_id in selected_new if fish_id]
    selected_retired = sorted(set(retired_ids or [_default_retired_id(all_ids, set(selected_new))]))
    missing = sorted(set(selected_new + selected_retired).difference(all_ids))
    if missing:
        raise ValueError(f"Event IDs are not present in reference_crops: {missing}")
    overlap = sorted(set(selected_new).intersection(selected_retired))
    if overlap:
        raise ValueError(f"IDs cannot be both new and retired: {overlap}")
    active_ids = [fish_id for fish_id in all_ids if fish_id not in set(selected_new + selected_retired)]
    if not active_ids:
        raise ValueError("Open-cohort event evaluation needs at least one active identity.")

    samples = _prepare_active_reference_root(dataset, active_ids, output)
    model_dir = output / "models"
    run_dir = output / "inference"
    model_dir.mkdir(parents=True, exist_ok=True)
    gallery_path = model_dir / "active_reid_gallery.json"
    gallery = build_gallery(output / "active_reference_crops", threshold=threshold, output=gallery_path)
    measurement_report = train_measurement_calibration(dataset, model_dir)
    pipeline = JointPipeline(
        dataset_dir=dataset,
        gallery_path=gallery_path,
        output_dir=run_dir,
        length_mm_per_pixel=float(measurement_report["length_mm_per_pixel"]),
        width_mm_per_pixel=float(measurement_report["width_mm_per_pixel"]),
        use_annotation_measurements=False,
        collect_unknown=True,
    )
    inference_summary = pipeline.run()
    instances = _load_instances(run_dir / "results")
    metrics, rows = _evaluate_instances(instances, set(active_ids), set(selected_new), set(selected_retired))
    _write_decision_csv(output / "open_cohort_event_decisions.csv", rows)

    protocol = {
        "dataset": str(dataset),
        "output": str(output),
        "all_ids": all_ids,
        "active_ids": active_ids,
        "new_ids": selected_new,
        "retired_ids": selected_retired,
        "threshold": threshold,
        "samples_per_active_identity": samples,
        "gallery_ids": gallery.fish_ids,
        "active_gallery": str(gallery_path),
        "measurement_report": measurement_report,
        "inference_summary": inference_summary,
        "decision_csv": str(output / "open_cohort_event_decisions.csv"),
    }
    write_json(output / "open_cohort_event_protocol.json", protocol)
    write_json(output / "open_cohort_event_metrics.json", metrics)
    _write_report(output, protocol, metrics)
    return {"protocol": protocol, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/open_cohort_event_eval"))
    parser.add_argument("--new-id", action="append", default=[])
    parser.add_argument("--retired-id", action="append", default=[])
    parser.add_argument("--threshold", type=float, default=0.82)
    args = parser.parse_args()
    report = evaluate_open_cohort_events(
        dataset=args.dataset,
        output=args.output,
        new_ids=args.new_id or None,
        retired_ids=args.retired_id or None,
        threshold=args.threshold,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

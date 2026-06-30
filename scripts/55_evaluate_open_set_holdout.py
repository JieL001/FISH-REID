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
export_deployment_bundle = _load_script_function("12_export_deployment_bundle.py", "export_deployment_bundle")


def _available_ids(dataset: Path) -> list[str]:
    ref_root = dataset / "reference_crops"
    return sorted(p.name for p in ref_root.iterdir() if p.is_dir())


def _default_holdout_ids(dataset: Path, ids: list[str], count: int) -> list[str]:
    manifest = dataset / "dataset_manifest.json"
    if manifest.exists():
        payload = read_json(manifest)
        candidate = str(payload.get("new_id_for_open_set_demo") or "").strip()
        if candidate in ids:
            return [candidate]
    if count <= 0:
        count = 1
    return ids[-count:]


def _prepare_known_reference_root(dataset: Path, known_ids: list[str], output: Path) -> dict[str, int]:
    source = dataset / "reference_crops"
    target = output / "known_reference_crops"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    samples: dict[str, int] = {}
    for fish_id in known_ids:
        src = source / fish_id
        dst = target / fish_id
        shutil.copytree(src, dst)
        samples[fish_id] = len([p for p in dst.iterdir() if p.is_file()])
    return samples


def _score_auc(known_scores: list[float], unknown_scores: list[float]) -> float | None:
    if not known_scores or not unknown_scores:
        return None
    wins = 0.0
    total = 0
    for ks in known_scores:
        for us in unknown_scores:
            total += 1
            if ks > us:
                wins += 1.0
            elif ks == us:
                wins += 0.5
    return round(wins / max(total, 1), 6)


def _load_instances(results: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            row = dict(inst)
            row["_result_file"] = path.name
            rows.append(row)
    return rows


def _evaluate_instances(instances: list[dict[str, Any]], holdout_ids: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    known_total = 0
    known_correct = 0
    known_false_unknown = 0
    known_wrong_known = 0
    unknown_total = 0
    unknown_rejected = 0
    unknown_false_accept = 0
    known_scores = []
    unknown_scores = []
    false_accept_pairs: dict[str, int] = {}

    for inst in instances:
        source = str(inst.get("source_fish_id") or "")
        pred = str(inst.get("predicted_id") or "")
        score = float(inst.get("score") or 0.0)
        is_unknown = source in holdout_ids
        if is_unknown:
            unknown_total += 1
            unknown_scores.append(score)
            if pred == "UNKNOWN":
                outcome = "unknown_correctly_rejected"
                unknown_rejected += 1
            else:
                outcome = "unknown_false_accept"
                unknown_false_accept += 1
                key = f"{source}->{pred}"
                false_accept_pairs[key] = false_accept_pairs.get(key, 0) + 1
        else:
            known_total += 1
            known_scores.append(score)
            if pred == source:
                outcome = "known_correct"
                known_correct += 1
            elif pred == "UNKNOWN":
                outcome = "known_false_unknown"
                known_false_unknown += 1
            else:
                outcome = "known_wrong_identity"
                known_wrong_known += 1
        rows.append(
            {
                "image": inst.get("image", ""),
                "frame_id": inst.get("frame_id", ""),
                "instance_id": inst.get("instance_id", ""),
                "source_fish_id": source,
                "predicted_id": pred,
                "score": score,
                "is_holdout_unknown": is_unknown,
                "outcome": outcome,
                "topk_json": json.dumps(inst.get("topk") or [], ensure_ascii=False),
            }
        )

    total = known_total + unknown_total
    metrics = {
        "instances": total,
        "known_instances": known_total,
        "unknown_instances": unknown_total,
        "known_rank1_accuracy": round(known_correct / max(known_total, 1), 6),
        "known_false_unknown_rate": round(known_false_unknown / max(known_total, 1), 6),
        "known_wrong_identity_rate": round(known_wrong_known / max(known_total, 1), 6),
        "unknown_recall": round(unknown_rejected / max(unknown_total, 1), 6),
        "unknown_false_accept_rate": round(unknown_false_accept / max(unknown_total, 1), 6),
        "operational_accuracy": round((known_correct + unknown_rejected) / max(total, 1), 6),
        "known_correct": known_correct,
        "known_false_unknown": known_false_unknown,
        "known_wrong_identity": known_wrong_known,
        "unknown_correctly_rejected": unknown_rejected,
        "unknown_false_accept": unknown_false_accept,
        "score_auc_known_vs_unknown": _score_auc(known_scores, unknown_scores),
        "known_score_mean": round(sum(known_scores) / max(len(known_scores), 1), 6),
        "unknown_score_mean": round(sum(unknown_scores) / max(len(unknown_scores), 1), 6),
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
        "is_holdout_unknown",
        "outcome",
        "topk_json",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(output: Path, protocol: dict[str, Any], metrics: dict[str, Any]) -> None:
    lines = [
        "# Open-set holdout evaluation",
        "",
        "This protocol removes one or more identities from the enrollment gallery and",
        "tests whether the system rejects those individuals as unknown while preserving",
        "identity accuracy for enrolled fish.",
        "",
        "## Protocol",
        "",
        f"- Dataset: `{protocol['dataset']}`",
        f"- Known/enrolled IDs: {', '.join(protocol['known_ids'])}",
        f"- Holdout unknown IDs: {', '.join(protocol['holdout_ids'])}",
        f"- Gallery threshold: {protocol['threshold']}",
        "",
        "## Metrics",
        "",
        f"- Instances: {metrics['instances']}",
        f"- Known instances: {metrics['known_instances']}",
        f"- Unknown holdout instances: {metrics['unknown_instances']}",
        f"- Known Rank-1 accuracy: {metrics['known_rank1_accuracy']:.4f}",
        f"- Unknown recall: {metrics['unknown_recall']:.4f}",
        f"- Unknown false-accept rate: {metrics['unknown_false_accept_rate']:.4f}",
        f"- Operational accuracy: {metrics['operational_accuracy']:.4f}",
        f"- Score AUROC, known vs unknown: {metrics['score_auc_known_vs_unknown']}",
        "",
        "## Interpretation",
        "",
        "This is not a closed-set classification score. It directly evaluates whether",
        "new fish held out from the gallery are routed to the unknown/enrollment path.",
        "",
    ]
    (output / "open_set_holdout_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_open_set_holdout(
    dataset: str | Path,
    output: str | Path,
    holdout_ids: list[str] | None = None,
    holdout_count: int = 1,
    threshold: float = 0.82,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    all_ids = _available_ids(dataset)
    if not all_ids:
        raise RuntimeError(f"No reference identities found under {dataset / 'reference_crops'}")
    selected_holdout = sorted(set(holdout_ids or _default_holdout_ids(dataset, all_ids, holdout_count)))
    missing = [fish_id for fish_id in selected_holdout if fish_id not in all_ids]
    if missing:
        raise ValueError(f"Holdout IDs are not present in reference_crops: {missing}")
    known_ids = [fish_id for fish_id in all_ids if fish_id not in selected_holdout]
    if not known_ids:
        raise ValueError("Open-set holdout needs at least one known/enrolled identity.")

    known_reference_root = output / "known_reference_crops"
    samples = _prepare_known_reference_root(dataset, known_ids, output)
    model_dir = output / "models"
    bundle = output / "deploy_bundle"
    run_dir = output / "inference"
    model_dir.mkdir(parents=True, exist_ok=True)

    gallery = build_gallery(known_reference_root, threshold=threshold, output=model_dir / "reid_gallery.json")
    measurement_report = train_measurement_calibration(dataset, model_dir)
    export_report = export_deployment_bundle(model_dir, bundle)

    config = read_json(bundle / "deployment_config.json")
    measurement = config["measurement"]
    pipeline = JointPipeline(
        dataset_dir=dataset,
        gallery_path=bundle / config["reid_gallery"],
        output_dir=run_dir,
        length_mm_per_pixel=float(measurement["length_mm_per_pixel"]),
        width_mm_per_pixel=float(measurement["width_mm_per_pixel"]),
        use_annotation_measurements=False,
        collect_unknown=True,
    )
    inference_summary = pipeline.run()
    instances = _load_instances(run_dir / "results")
    metrics, rows = _evaluate_instances(instances, set(selected_holdout))
    _write_decision_csv(output / "open_set_holdout_decisions.csv", rows)

    protocol = {
        "dataset": str(dataset),
        "output": str(output),
        "all_ids": all_ids,
        "known_ids": known_ids,
        "holdout_ids": selected_holdout,
        "threshold": threshold,
        "samples_per_known_identity": samples,
        "gallery_ids": gallery.fish_ids,
        "measurement_report": measurement_report,
        "export_report": export_report,
        "inference_summary": inference_summary,
        "decision_csv": str(output / "open_set_holdout_decisions.csv"),
    }
    write_json(output / "open_set_holdout_protocol.json", protocol)
    write_json(output / "open_set_holdout_metrics.json", metrics)
    _write_report(output, protocol, metrics)
    return {"protocol": protocol, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/open_set_holdout_eval"))
    parser.add_argument("--holdout-id", action="append", default=[])
    parser.add_argument("--holdout-count", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.82)
    args = parser.parse_args()
    report = evaluate_open_set_holdout(
        dataset=args.dataset,
        output=args.output,
        holdout_ids=args.holdout_id or None,
        holdout_count=args.holdout_count,
        threshold=args.threshold,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

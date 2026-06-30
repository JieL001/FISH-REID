from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.pipeline import JointPipeline
from fish_industrial.utils import read_json, write_json
from fish_industrial.vmf_identity import VMFIdentityModel, build_vmf_identity_model


def _load_script(script_name: str):
    script_path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


holdout_tools = _load_script("55_evaluate_open_set_holdout.py")
train_measurement_calibration = _load_script("11_train_measurement_calibration.py").train_measurement_calibration


def _write_report(output: Path, protocol: dict, metrics: dict) -> None:
    lines = [
        "# vMF open-set holdout evaluation",
        "",
        "This protocol evaluates a probabilistic vMF identity head rather than a",
        "plain prototype classifier. Each enrolled fish is represented by a mean",
        "direction and concentration on the normalized feature hypersphere.",
        "",
        "## Protocol",
        "",
        f"- Dataset: `{protocol['dataset']}`",
        f"- Known/enrolled IDs: {', '.join(protocol['known_ids'])}",
        f"- Holdout unknown IDs: {', '.join(protocol['holdout_ids'])}",
        f"- Score threshold: {protocol['score_threshold']}",
        f"- Posterior threshold: {protocol['posterior_threshold']}",
        "",
        "## Metrics",
        "",
        f"- Instances: {metrics['instances']}",
        f"- Known Rank-1 accuracy: {metrics['known_rank1_accuracy']:.4f}",
        f"- Unknown recall: {metrics['unknown_recall']:.4f}",
        f"- Unknown false-accept rate: {metrics['unknown_false_accept_rate']:.4f}",
        f"- Operational accuracy: {metrics['operational_accuracy']:.4f}",
        f"- Score AUROC, known vs unknown: {metrics['score_auc_known_vs_unknown']}",
        "",
    ]
    (output / "vmf_open_set_holdout_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_vmf_open_set_holdout(
    dataset: str | Path,
    output: str | Path,
    holdout_ids: list[str] | None = None,
    holdout_count: int = 1,
    score_threshold: float = 0.82,
    posterior_threshold: float = 0.80,
    kappa_scale: float = 0.08,
) -> dict:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    all_ids = holdout_tools._available_ids(dataset)
    selected_holdout = sorted(set(holdout_ids or holdout_tools._default_holdout_ids(dataset, all_ids, holdout_count)))
    known_ids = [fish_id for fish_id in all_ids if fish_id not in selected_holdout]
    if not known_ids:
        raise ValueError("vMF open-set holdout needs at least one known/enrolled identity.")
    samples = holdout_tools._prepare_known_reference_root(dataset, known_ids, output)

    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    vmf_model_path = model_dir / "vmf_identity_model.json"
    vmf_report = build_vmf_identity_model(
        reference_root=output / "known_reference_crops",
        output=vmf_model_path,
        score_threshold=score_threshold,
        posterior_threshold=posterior_threshold,
        kappa_scale=kappa_scale,
    )
    measurement_report = train_measurement_calibration(dataset, model_dir)
    model = VMFIdentityModel.load(vmf_model_path)
    run_dir = output / "inference"
    pipeline = JointPipeline(
        dataset_dir=dataset,
        gallery_path=None,
        output_dir=run_dir,
        length_mm_per_pixel=float(measurement_report["length_mm_per_pixel"]),
        width_mm_per_pixel=float(measurement_report["width_mm_per_pixel"]),
        use_annotation_measurements=False,
        collect_unknown=True,
        reid_backend=model,
    )
    inference_summary = pipeline.run()
    instances = holdout_tools._load_instances(run_dir / "results")
    metrics, rows = holdout_tools._evaluate_instances(instances, set(selected_holdout))
    holdout_tools._write_decision_csv(output / "vmf_open_set_holdout_decisions.csv", rows)

    protocol = {
        "dataset": str(dataset),
        "output": str(output),
        "all_ids": all_ids,
        "known_ids": known_ids,
        "holdout_ids": selected_holdout,
        "samples_per_known_identity": samples,
        "vmf_model": str(vmf_model_path),
        "vmf_report": vmf_report,
        "measurement_report": measurement_report,
        "inference_summary": inference_summary,
        "score_threshold": score_threshold,
        "posterior_threshold": posterior_threshold,
        "kappa_scale": kappa_scale,
    }
    write_json(output / "vmf_open_set_holdout_protocol.json", protocol)
    write_json(output / "vmf_open_set_holdout_metrics.json", metrics)
    _write_report(output, protocol, metrics)
    return {"protocol": protocol, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/vmf_open_set_holdout_eval"))
    parser.add_argument("--holdout-id", action="append", default=[])
    parser.add_argument("--holdout-count", type=int, default=1)
    parser.add_argument("--score-threshold", type=float, default=0.82)
    parser.add_argument("--posterior-threshold", type=float, default=0.80)
    parser.add_argument("--kappa-scale", type=float, default=0.08)
    args = parser.parse_args()
    report = evaluate_vmf_open_set_holdout(
        dataset=args.dataset,
        output=args.output,
        holdout_ids=args.holdout_id or None,
        holdout_count=args.holdout_count,
        score_threshold=args.score_threshold,
        posterior_threshold=args.posterior_threshold,
        kappa_scale=args.kappa_scale,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

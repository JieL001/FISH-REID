from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.canonicalization import export_canonical_dataset
from fish_industrial.utils import write_json


def _load_script(script_name: str):
    path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


open_set_mod = _load_script("55_evaluate_open_set_holdout.py")
vmf_mod = _load_script("57_evaluate_vmf_open_set_holdout.py")


def _metric_subset(report: dict) -> dict:
    metrics = report["metrics"]
    return {
        "known_rank1_accuracy": metrics.get("known_rank1_accuracy"),
        "unknown_recall": metrics.get("unknown_recall"),
        "unknown_false_accept_rate": metrics.get("unknown_false_accept_rate"),
        "operational_accuracy": metrics.get("operational_accuracy"),
        "score_auc_known_vs_unknown": metrics.get("score_auc_known_vs_unknown"),
    }


def _write_report(output: Path, summary: dict) -> None:
    rows = summary["comparisons"]
    lines = [
        "# Raw vs canonical open-set evaluation",
        "",
        "This experiment tests whether head-tail/body-width canonicalization can be",
        "used as an anatomy-normalized identity input. The same open-set holdout",
        "protocol is run on the raw dataset and the canonicalized dataset.",
        "",
        "| Input | Head | Known R1 | Unknown recall | False accept | Operational acc. | AUROC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {input} | {head} | {known_rank1_accuracy:.4f} | {unknown_recall:.4f} | "
            "{unknown_false_accept_rate:.4f} | {operational_accuracy:.4f} | {score_auc_known_vs_unknown} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Canonicalization is considered useful when it preserves open-set rejection",
            "while improving score separation, hard-pair stability, or downstream",
            "tracklet consistency on larger datasets.",
            "",
        ]
    )
    (output / "canonicalization_open_set_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_canonicalization_open_set(
    dataset: str | Path,
    output: str | Path,
    holdout_ids: list[str] | None = None,
    holdout_count: int = 1,
    threshold: float = 0.82,
    score_threshold: float = 0.82,
    posterior_threshold: float = 0.80,
) -> dict:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    canonical_dataset = output / "canonical_dataset"
    canonical_manifest = export_canonical_dataset(dataset=dataset, output=canonical_dataset)

    raw_proto = open_set_mod.evaluate_open_set_holdout(
        dataset=dataset,
        output=output / "raw_prototype_open_set",
        holdout_ids=holdout_ids,
        holdout_count=holdout_count,
        threshold=threshold,
    )
    canon_proto = open_set_mod.evaluate_open_set_holdout(
        dataset=canonical_dataset,
        output=output / "canonical_prototype_open_set",
        holdout_ids=holdout_ids,
        holdout_count=holdout_count,
        threshold=threshold,
    )
    raw_vmf = vmf_mod.evaluate_vmf_open_set_holdout(
        dataset=dataset,
        output=output / "raw_vmf_open_set",
        holdout_ids=holdout_ids,
        holdout_count=holdout_count,
        score_threshold=score_threshold,
        posterior_threshold=posterior_threshold,
    )
    canon_vmf = vmf_mod.evaluate_vmf_open_set_holdout(
        dataset=canonical_dataset,
        output=output / "canonical_vmf_open_set",
        holdout_ids=holdout_ids,
        holdout_count=holdout_count,
        score_threshold=score_threshold,
        posterior_threshold=posterior_threshold,
    )

    comparisons = []
    for name, head, report in [
        ("raw", "prototype", raw_proto),
        ("canonical", "prototype", canon_proto),
        ("raw", "vMF", raw_vmf),
        ("canonical", "vMF", canon_vmf),
    ]:
        row = {"input": name, "head": head}
        row.update(_metric_subset(report))
        comparisons.append(row)

    summary = {
        "dataset": str(dataset),
        "output": str(output),
        "canonical_dataset": str(canonical_dataset),
        "canonical_manifest": canonical_manifest,
        "comparisons": comparisons,
    }
    write_json(output / "canonicalization_open_set_summary.json", summary)
    _write_report(output, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/canonicalization_open_set_eval"))
    parser.add_argument("--holdout-id", action="append", default=[])
    parser.add_argument("--holdout-count", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.82)
    parser.add_argument("--score-threshold", type=float, default=0.82)
    parser.add_argument("--posterior-threshold", type=float, default=0.80)
    args = parser.parse_args()
    report = evaluate_canonicalization_open_set(
        dataset=args.dataset,
        output=args.output,
        holdout_ids=args.holdout_id or None,
        holdout_count=args.holdout_count,
        threshold=args.threshold,
        score_threshold=args.score_threshold,
        posterior_threshold=args.posterior_threshold,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

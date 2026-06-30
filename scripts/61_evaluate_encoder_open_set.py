from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.canonicalization import export_canonical_dataset
from fish_industrial.encoder_benchmark import evaluate_encoder_dataset, safe_encoder_name, write_encoder_benchmark_report
from fish_industrial.utils import write_json


def evaluate_encoder_open_set(
    dataset: str | Path,
    output: str | Path,
    encoders: list[str],
    holdout_ids: list[str] | None = None,
    holdout_count: int = 1,
    threshold: float = 0.82,
    max_reference_per_id: int = 20,
    include_canonical: bool = True,
    overwrite: bool = True,
) -> dict:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists() and overwrite:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    inputs = [("raw", dataset)]
    canonical_manifest = None
    if include_canonical:
        canonical_dataset = output / "canonical_dataset"
        canonical_manifest = export_canonical_dataset(dataset=dataset, output=canonical_dataset)
        inputs.append(("canonical", canonical_dataset))

    comparisons = []
    for input_name, input_dataset in inputs:
        for encoder in encoders:
            encoder_slug = safe_encoder_name(encoder)
            report = evaluate_encoder_dataset(
                dataset=input_dataset,
                encoder_name=encoder,
                output=output / input_name / encoder_slug,
                holdout_ids=holdout_ids,
                holdout_count=holdout_count,
                threshold=threshold,
                max_reference_per_id=max_reference_per_id,
            )
            comparisons.append(
                {
                    "input": input_name,
                    "encoder": encoder,
                    "dataset": str(input_dataset),
                    "metrics": report["metrics"],
                    "report": str(output / input_name / encoder_slug / f"{encoder_slug}_open_set_report.json"),
                }
            )

    summary = {
        "dataset": str(dataset),
        "output": str(output),
        "encoders": encoders,
        "threshold": threshold,
        "holdout_ids": holdout_ids,
        "holdout_count": holdout_count,
        "include_canonical": include_canonical,
        "canonical_manifest": canonical_manifest,
        "comparisons": comparisons,
    }
    write_json(output / "encoder_open_set_summary.json", summary)
    write_encoder_benchmark_report(output / "encoder_open_set_report.md", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate identity encoders under an open-set holdout protocol.")
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/encoder_open_set_eval"))
    parser.add_argument("--encoder", action="append", default=[])
    parser.add_argument("--holdout-id", action="append", default=[])
    parser.add_argument("--holdout-count", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.82)
    parser.add_argument("--max-reference-per-id", type=int, default=20)
    parser.add_argument("--no-canonical", action="store_true")
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    encoders = args.encoder or ["hsv", "color_texture"]
    summary = evaluate_encoder_open_set(
        dataset=args.dataset,
        output=args.output,
        encoders=encoders,
        holdout_ids=args.holdout_id or None,
        holdout_count=args.holdout_count,
        threshold=args.threshold,
        max_reference_per_id=args.max_reference_per_id,
        include_canonical=not args.no_canonical,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

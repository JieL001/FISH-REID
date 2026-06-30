from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.canonicalization import export_canonical_dataset
from fish_industrial.texture_identity_field import (
    _available_ids,
    _default_holdout_ids,
    build_texture_identity_field,
    evaluate_texture_identity_field,
    write_texture_identity_field_report,
)
from fish_industrial.utils import write_json


def evaluate_identity_field_open_set(
    dataset: str | Path,
    output: str | Path,
    holdout_ids: list[str] | None = None,
    holdout_count: int = 1,
    threshold: float = 0.50,
    min_margin: float = 0.0,
    temperature: float = 1.0,
    field_height: int = 64,
    field_width: int = 128,
    min_std: float = 0.035,
    max_reference_per_id: int = 30,
    overwrite: bool = True,
) -> dict:
    dataset = Path(dataset)
    output = Path(output)
    if output.exists() and overwrite:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    canonical_dataset = output / "canonical_dataset"
    canonical_manifest = export_canonical_dataset(dataset=dataset, output=canonical_dataset)
    all_ids = _available_ids(canonical_dataset)
    selected_holdout = sorted(set(holdout_ids or _default_holdout_ids(canonical_dataset, all_ids, holdout_count)))
    known_ids = [fish_id for fish_id in all_ids if fish_id not in set(selected_holdout)]
    if not known_ids:
        raise ValueError("At least one known identity is required after holdout.")

    field = build_texture_identity_field(
        dataset=canonical_dataset,
        output=output / "field_model",
        known_ids=known_ids,
        field_size=(field_height, field_width),
        min_std=min_std,
        max_reference_per_id=max_reference_per_id,
    )
    evaluation = evaluate_texture_identity_field(
        dataset=canonical_dataset,
        field_metadata=output / "field_model" / "identity_texture_field.json",
        output=output / "field_open_set_eval",
        holdout_ids=selected_holdout,
        threshold=threshold,
        min_margin=min_margin,
        temperature=temperature,
    )
    summary = {
        "dataset": str(dataset),
        "output": str(output),
        "canonical_dataset": str(canonical_dataset),
        "canonical_manifest": canonical_manifest,
        "all_ids": all_ids,
        "known_ids": known_ids,
        "holdout_ids": selected_holdout,
        "field": field,
        "evaluation": evaluation,
    }
    write_json(output / "identity_field_open_set_summary.json", summary)
    write_texture_identity_field_report(output / "identity_field_open_set_report.md", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate canonical texture identity fields under open-set holdout.")
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/identity_field_open_set_eval"))
    parser.add_argument("--holdout-id", action="append", default=[])
    parser.add_argument("--holdout-count", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--min-margin", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--field-height", type=int, default=64)
    parser.add_argument("--field-width", type=int, default=128)
    parser.add_argument("--min-std", type=float, default=0.035)
    parser.add_argument("--max-reference-per-id", type=int, default=30)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    report = evaluate_identity_field_open_set(
        dataset=args.dataset,
        output=args.output,
        holdout_ids=args.holdout_id or None,
        holdout_count=args.holdout_count,
        threshold=args.threshold,
        min_margin=args.min_margin,
        temperature=args.temperature,
        field_height=args.field_height,
        field_width=args.field_width,
        min_std=args.min_std,
        max_reference_per_id=args.max_reference_per_id,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def _load_manifest(inference_dataset: Path) -> dict:
    manifest_path = inference_dataset / "inference_input_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing inference input manifest: {manifest_path}. "
            "Run scripts/45_prepare_inference_inputs.py first."
        )
    return read_json(manifest_path)


def _source_stem(record: dict) -> str:
    source = str(record.get("source") or "")
    if source:
        return Path(source).stem
    return Path(str(record.get("image") or "")).stem


def _copy_from_source_annotations(
    manifest: dict,
    source_annotations: Path,
    output_results: Path,
    keep_source_fish_id: bool,
) -> tuple[int, list[str]]:
    written = 0
    missing: list[str] = []
    for record in manifest.get("records", []):
        out_image = record["image"]
        out_stem = Path(out_image).stem
        anno_path = source_annotations / f"{_source_stem(record)}.json"
        if not anno_path.exists():
            missing.append(str(anno_path))
            continue
        payload = read_json(anno_path)
        payload["image"] = out_image
        payload["camera_id"] = record.get("camera_id", payload.get("camera_id", "c1"))
        payload["frame_id"] = record.get("frame_id", payload.get("frame_id", 0))
        for idx, inst in enumerate(payload.get("instances", [])):
            inst.setdefault("instance_id", idx)
            inst["camera_id"] = payload["camera_id"]
            inst["frame_id"] = payload["frame_id"]
            if not keep_source_fish_id:
                inst.pop("fish_id", None)
        write_json(output_results / f"{out_stem}.json", payload)
        written += 1
    return written, missing


def _copy_from_external_results(manifest: dict, external_results: Path, output_results: Path) -> tuple[int, list[str]]:
    written = 0
    missing: list[str] = []
    for record in manifest.get("records", []):
        image = record["image"]
        stem = Path(image).stem
        candidates = [external_results / f"{stem}.json", external_results / f"{_source_stem(record)}.json"]
        src = next((path for path in candidates if path.exists()), None)
        if src is None:
            missing.append(str(candidates[0]))
            continue
        payload = read_json(src)
        payload["image"] = image
        payload.setdefault("camera_id", record.get("camera_id", "c1"))
        payload.setdefault("frame_id", record.get("frame_id", 0))
        for idx, inst in enumerate(payload.get("instances", [])):
            inst.setdefault("instance_id", idx)
            inst.setdefault("camera_id", payload["camera_id"])
            inst.setdefault("frame_id", payload["frame_id"])
        write_json(output_results / f"{stem}.json", payload)
        written += 1
    return written, missing


def prepare_external_measurement_json(
    inference_dataset: str | Path,
    bundle: str | Path,
    source_annotations: str | Path | None = None,
    external_results: str | Path | None = None,
    results_dir_name: str = "measurement_results",
    keep_source_fish_id: bool = False,
    overwrite: bool = False,
) -> dict:
    inference_dataset = Path(inference_dataset)
    bundle = Path(bundle)
    if bool(source_annotations) == bool(external_results):
        raise ValueError("Provide exactly one of --source-annotations or --external-results.")
    if not bundle.exists():
        raise FileNotFoundError(f"Deployment bundle not found: {bundle}")

    manifest = _load_manifest(inference_dataset)
    output_results = bundle / results_dir_name
    if output_results.exists() and overwrite:
        shutil.rmtree(output_results)
    output_results.mkdir(parents=True, exist_ok=True)

    if source_annotations:
        written, missing = _copy_from_source_annotations(
            manifest=manifest,
            source_annotations=Path(source_annotations),
            output_results=output_results,
            keep_source_fish_id=keep_source_fish_id,
        )
        source_kind = "source_annotations"
    else:
        written, missing = _copy_from_external_results(
            manifest=manifest,
            external_results=Path(external_results),
            output_results=output_results,
        )
        source_kind = "external_results"

    backend_config = {"kind": "external_json", "results_dir": results_dir_name}
    write_json(bundle / "measurement_backend.json", backend_config)
    report = {
        "inference_dataset": str(inference_dataset),
        "bundle": str(bundle),
        "source_kind": source_kind,
        "results_dir": str(output_results),
        "measurement_backend_config": str(bundle / "measurement_backend.json"),
        "expected_records": len(manifest.get("records", [])),
        "written_results": written,
        "missing_results": missing,
        "ready": written > 0 and not missing,
        "next_step": (
            f"python scripts/13_infer_deployment.py --dataset {inference_dataset} "
            f"--bundle {bundle} --output outputs/production_inference"
        ),
    }
    write_json(bundle / "external_measurement_prepare_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-dataset", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--source-annotations")
    parser.add_argument("--external-results")
    parser.add_argument("--results-dir-name", default="measurement_results")
    parser.add_argument("--keep-source-fish-id", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(
        prepare_external_measurement_json(
            inference_dataset=args.inference_dataset,
            bundle=args.bundle,
            source_annotations=args.source_annotations,
            external_results=args.external_results,
            results_dir_name=args.results_dir_name,
            keep_source_fish_id=args.keep_source_fish_id,
            overwrite=args.overwrite,
        )
    )


if __name__ == "__main__":
    main()

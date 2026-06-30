from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.feature_encoders import DinoV2Encoder
from fish_industrial.utils import crop_xyxy, list_images, read_json, write_json


def _torch_status() -> dict[str, Any]:
    try:
        import torch

        hub_dir = Path(torch.hub.get_dir())
        return {
            "available": True,
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "hub_dir": str(hub_dir),
            "hub_dir_exists": hub_dir.exists(),
            "hub_repo_candidates": [
                str(path)
                for path in hub_dir.glob("facebookresearch_dinov2*")
                if path.exists()
            ],
            "checkpoint_candidates": [
                str(path)
                for path in (hub_dir / "checkpoints").glob("*dinov2*")
                if path.exists()
            ]
            if (hub_dir / "checkpoints").exists()
            else [],
        }
    except Exception as exc:
        return {"available": False, "error": repr(exc)}


def _collect_sample_crops(dataset: Path, sample_count: int) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    annotation_dir = dataset / "annotations"
    if annotation_dir.exists():
        for anno_path in sorted(annotation_dir.glob("*.json")):
            payload = read_json(anno_path)
            image_name = payload.get("image") or f"{anno_path.stem}.jpg"
            image_path = dataset / "images" / image_name
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            for idx, inst in enumerate(payload.get("instances", [])):
                crop = crop_xyxy(image, inst.get("bbox_xyxy", [0, 0, image.shape[1], image.shape[0]]))
                if crop.size == 0:
                    continue
                samples.append(
                    {
                        "source": "annotation_crop",
                        "image": image_name,
                        "annotation": str(anno_path),
                        "fish_id": str(inst.get("fish_id") or inst.get("source_fish_id") or ""),
                        "instance_index": idx,
                        "shape": list(crop.shape),
                        "image_bgr": crop,
                    }
                )
                if len(samples) >= sample_count:
                    return samples

    reference_root = dataset / "reference_crops"
    if reference_root.exists():
        for fish_dir in sorted(path for path in reference_root.iterdir() if path.is_dir()):
            for crop_path in list_images(fish_dir):
                image = cv2.imread(str(crop_path))
                if image is None:
                    continue
                samples.append(
                    {
                        "source": "reference_crop",
                        "image": str(crop_path),
                        "fish_id": fish_dir.name,
                        "shape": list(image.shape),
                        "image_bgr": image,
                    }
                )
                if len(samples) >= sample_count:
                    return samples
    return samples


def _public_sample(sample: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sample.items() if key != "image_bgr"}


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    torch_info = report["torch"]
    load = report["model_load"]
    benchmark = report.get("benchmark")
    lines = [
        "# DINOv2 encoder preflight",
        "",
        "This check keeps DINOv2 optional. It does not run during the default",
        "open-cohort lifecycle smoke test because loading DINOv2 may download",
        "large PyTorch Hub weights.",
        "",
        "## Environment",
        "",
        f"- Python: `{report['python']}`",
        f"- Platform: `{report['platform']}`",
        f"- Torch available: `{torch_info.get('available')}`",
        f"- Torch version: `{torch_info.get('version')}`",
        f"- Torch CUDA runtime: `{torch_info.get('cuda_runtime')}`",
        f"- CUDA available: `{torch_info.get('cuda_available')}`",
        f"- Device: `{torch_info.get('device')}`",
        f"- Torch Hub cache: `{torch_info.get('hub_dir')}`",
        "",
        "## Cache",
        "",
        f"- Cached DINOv2 repos: `{len(torch_info.get('hub_repo_candidates', []))}`",
        f"- Cached DINOv2 checkpoints: `{len(torch_info.get('checkpoint_candidates', []))}`",
        "",
        "## Dataset sample",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Samples found: `{report['sample_count_found']}`",
        "",
        "## Model load",
        "",
        f"- Requested: `{load.get('requested')}`",
        f"- Success: `{load.get('success')}`",
        f"- Device: `{load.get('device')}`",
        f"- Feature dimension: `{load.get('feature_dim')}`",
        f"- Seconds: `{load.get('seconds')}`",
    ]
    if load.get("error"):
        lines.extend(["", "### Load error", "", "```text", str(load["error"]), "```"])
    if benchmark:
        lines.extend(
            [
                "",
                "## Optional benchmark",
                "",
                f"- Requested: `{benchmark.get('requested')}`",
                f"- Success: `{benchmark.get('success')}`",
                f"- Output: `{benchmark.get('output')}`",
            ]
        )
        if benchmark.get("error"):
            lines.extend(["", "### Benchmark error", "", "```text", str(benchmark["error"]), "```"])
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If `--load-model` succeeds, DINOv2 is usable as a replaceable identity encoder.",
            "- If loading fails because weights are missing or the network is blocked, the rest of",
            "  the project remains usable; rerun this check after pre-caching the PyTorch Hub model.",
            "- Use `--run-benchmark` only when the model is available and you want DINOv2 included",
            "  in the open-set encoder comparison.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_encoder_eval_module():
    module_path = ROOT / "scripts" / "61_evaluate_encoder_open_set.py"
    spec = importlib.util.spec_from_file_location("evaluate_encoder_open_set_module", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load benchmark module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_dinov2_encoder(
    dataset: str | Path,
    output: str | Path,
    sample_count: int = 4,
    load_model: bool = False,
    run_benchmark: bool = False,
    benchmark_threshold: float = 0.82,
    benchmark_no_canonical: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    samples = _collect_sample_crops(dataset, sample_count)
    report: dict[str, Any] = {
        "dataset": str(dataset),
        "output": str(output),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torch": _torch_status(),
        "sample_count_requested": sample_count,
        "sample_count_found": len(samples),
        "samples": [_public_sample(sample) for sample in samples],
        "model_load": {"requested": load_model or run_benchmark, "success": None},
    }

    if load_model or run_benchmark:
        start = time.perf_counter()
        try:
            encoder = DinoV2Encoder()
            features = []
            for sample in samples:
                features.append(encoder.extract(sample["image_bgr"]))
            report["model_load"] = {
                "requested": True,
                "success": True,
                "device": encoder.device,
                "feature_dim": int(features[0].shape[0]) if features else None,
                "features_extracted": len(features),
                "seconds": round(time.perf_counter() - start, 3),
            }
        except Exception as exc:
            report["model_load"] = {
                "requested": True,
                "success": False,
                "seconds": round(time.perf_counter() - start, 3),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }

    if run_benchmark:
        bench_output = output / "dinov2_open_set_benchmark"
        report["benchmark"] = {"requested": True, "success": None, "output": str(bench_output)}
        if report["model_load"].get("success") is True:
            try:
                evaluate_module = _load_encoder_eval_module()
                summary = evaluate_module.evaluate_encoder_open_set(
                    dataset=dataset,
                    output=bench_output,
                    encoders=["dinov2_vits14"],
                    threshold=benchmark_threshold,
                    include_canonical=not benchmark_no_canonical,
                    overwrite=True,
                )
                report["benchmark"] = {
                    "requested": True,
                    "success": True,
                    "output": str(bench_output),
                    "summary": summary,
                }
            except Exception as exc:
                report["benchmark"] = {
                    "requested": True,
                    "success": False,
                    "output": str(bench_output),
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
        else:
            report["benchmark"] = {
                "requested": True,
                "success": False,
                "output": str(bench_output),
                "error": "DINOv2 model did not load; benchmark skipped.",
            }

    write_json(output / "dinov2_encoder_check.json", report)
    _write_markdown_report(output / "dinov2_encoder_check.md", report)

    failed = (
        (load_model or run_benchmark) and report["model_load"].get("success") is not True
    ) or (run_benchmark and report.get("benchmark", {}).get("success") is not True)
    if strict and failed:
        raise SystemExit(2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight optional DINOv2 identity encoder support without forcing it into default smoke tests."
    )
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "outputs/dinov2_encoder_check"))
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--load-model", action="store_true", help="Instantiate DINOv2; may download PyTorch Hub weights.")
    parser.add_argument(
        "--run-benchmark",
        action="store_true",
        help="Run open-set encoder benchmark with DINOv2. Implies --load-model.",
    )
    parser.add_argument("--benchmark-threshold", type=float, default=0.82)
    parser.add_argument("--benchmark-no-canonical", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if requested loading/benchmark fails.")
    args = parser.parse_args()

    report = check_dinov2_encoder(
        dataset=args.dataset,
        output=args.output,
        sample_count=args.sample_count,
        load_model=args.load_model,
        run_benchmark=args.run_benchmark,
        benchmark_threshold=args.benchmark_threshold,
        benchmark_no_canonical=args.benchmark_no_canonical,
        strict=args.strict,
    )
    printable = dict(report)
    if "samples" in printable:
        printable["samples"] = printable["samples"][: args.sample_count]
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

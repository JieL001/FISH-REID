from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.pipeline import JointPipeline
from fish_industrial.utils import read_json
from fish_industrial.backends.measurement_backend import load_measurement_backend_from_bundle
from fish_industrial.backends.reid_backend import CADLClipReIDBackend


def _load_reid_backend_from_bundle(bundle: Path):
    backend_config = bundle / "reid_backend.json"
    if not backend_config.exists():
        return None
    payload = read_json(backend_config)
    if payload.get("enabled") is False:
        return None
    kind = payload.get("kind")
    if kind != "cadl_clipreid":
        raise ValueError(f"Unsupported ReID backend kind: {kind}")
    return CADLClipReIDBackend(
        gallery_path=bundle / payload["gallery"],
        backend_module=bundle / payload["backend_module"],
        config_path=bundle / payload["config_path"] if payload.get("config_path") else None,
        checkpoint_path=bundle / payload["checkpoint_path"] if payload.get("checkpoint_path") else None,
        device=payload.get("device", "cuda"),
    )


def infer_deployment(dataset: str | Path, bundle: str | Path, output: str | Path) -> dict:
    bundle = Path(bundle)
    config = read_json(bundle / "deployment_config.json")
    measurement = config["measurement"]
    measurement_backend = load_measurement_backend_from_bundle(bundle)
    reid_backend = _load_reid_backend_from_bundle(bundle)
    pipeline = JointPipeline(
        dataset_dir=dataset,
        gallery_path=None if reid_backend is not None else bundle / config["reid_gallery"],
        output_dir=output,
        length_mm_per_pixel=float(measurement["length_mm_per_pixel"]),
        width_mm_per_pixel=float(measurement["width_mm_per_pixel"]),
        use_annotation_measurements=False,
        collect_unknown=True,
        measurement_backend=measurement_backend,
        reid_backend=reid_backend,
    )
    return pipeline.run()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--bundle", default=str(ROOT / "deploy_bundle"))
    parser.add_argument("--output", default=str(ROOT / "outputs/deploy_inference"))
    args = parser.parse_args()
    print(infer_deployment(args.dataset, args.bundle, args.output))


if __name__ == "__main__":
    main()

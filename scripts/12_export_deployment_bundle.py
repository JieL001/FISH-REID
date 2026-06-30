from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def export_deployment_bundle(model_dir: str | Path, output: str | Path) -> dict:
    model_dir = Path(model_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    required = {
        "reid_gallery": model_dir / "reid_gallery.json",
        "measurement_calibration": model_dir / "measurement_calibration.json",
    }
    for name, path in required.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name}: {path}")
        shutil.copy2(path, output / path.name)
    config = {
        "bundle_version": "0.1.0",
        "reid_gallery": "reid_gallery.json",
        "measurement_calibration": "measurement_calibration.json",
        "reid": read_json(output / "reid_gallery.json"),
        "measurement": read_json(output / "measurement_calibration.json"),
    }
    write_json(output / "deployment_config.json", config)
    return {
        "bundle": str(output),
        "files": ["deployment_config.json", "reid_gallery.json", "measurement_calibration.json"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    parser.add_argument("--output", default=str(ROOT / "deploy_bundle"))
    args = parser.parse_args()
    print(export_deployment_bundle(args.model_dir, args.output))


if __name__ == "__main__":
    main()

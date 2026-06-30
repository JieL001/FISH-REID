from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.risk_control import calibrate_from_labeled_instances
from fish_industrial.utils import read_json, write_json


def _iter_instances(results: Path) -> list[dict[str, Any]]:
    instances: list[dict[str, Any]] = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            row = dict(inst)
            row["_result_file"] = str(path)
            instances.append(row)
    return instances


def calibrate(results: str | Path, output: str | Path, alpha: float = 0.05) -> dict[str, Any]:
    results = Path(results)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    instances = _iter_instances(results)
    labeled = [inst for inst in instances if inst.get("source_fish_id") or inst.get("fish_id")]
    calibration = calibrate_from_labeled_instances(labeled, alpha=alpha)
    report = {
        "results": str(results),
        "alpha": alpha,
        "instances": len(instances),
        "labeled_instances": len(labeled),
        "calibration": calibration.__dict__,
        "interpretation": (
            "Use score_threshold to form a conformal prediction set from top-k ReID scores. "
            "Singleton sets can be auto-accepted; empty or multi-ID sets should be reviewed."
        ),
    }
    write_json(output / "conformal_identity_calibration.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/deploy_inference_after_continual/results"))
    parser.add_argument("--output", default=str(ROOT / "outputs/conformal_identity_calibration"))
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.results, args.output, args.alpha), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

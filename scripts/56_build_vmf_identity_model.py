from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.vmf_identity import build_vmf_identity_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", default=str(ROOT / "data/demo_dataset/reference_crops"))
    parser.add_argument("--output", default=str(ROOT / "models/vmf_identity_model.json"))
    parser.add_argument("--score-threshold", type=float, default=0.82)
    parser.add_argument("--posterior-threshold", type=float, default=0.80)
    parser.add_argument("--kappa-scale", type=float, default=0.08)
    parser.add_argument("--max-kappa", type=float, default=300.0)
    args = parser.parse_args()
    report = build_vmf_identity_model(
        reference_root=args.reference_root,
        output=args.output,
        score_threshold=args.score_threshold,
        posterior_threshold=args.posterior_threshold,
        kappa_scale=args.kappa_scale,
        max_kappa=args.max_kappa,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

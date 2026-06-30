from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.backends.reid_backend import build_cadl_gallery_from_folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", default=str(ROOT / "data/demo_dataset/reference_crops"))
    parser.add_argument("--backend-module", required=True)
    parser.add_argument("--output", default=str(ROOT / "models/cadl_gallery.json"))
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    payload = build_cadl_gallery_from_folder(
        reference_root=args.reference_root,
        backend_module=args.backend_module,
        output=args.output,
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        threshold=args.threshold,
        device=args.device,
    )
    print({"gallery": args.output, "identities": len(payload["fish_ids"])})


if __name__ == "__main__":
    main()

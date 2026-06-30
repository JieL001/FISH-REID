from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.bayesian_identity import priors_from_profiles
from fish_industrial.utils import read_json, write_json


def build_priors(profiles: str | Path, output: str | Path, min_cv: float = 0.03, min_std: float = 0.05) -> dict:
    profiles = Path(profiles)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = read_json(profiles)
    priors = priors_from_profiles(payload, min_cv=min_cv, min_std=min_std)
    report = {
        "profiles": str(profiles),
        "identity_count": len(priors),
        "min_cv": min_cv,
        "min_std": min_std,
        "priors": {
            fish_id: {
                "observations": prior.observations,
                "traits": prior.traits,
            }
            for fish_id, prior in priors.items()
        },
    }
    write_json(output / "morphometric_identity_priors.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", default=str(ROOT / "outputs/identity_profiles_after_continual/identity_profiles.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/morphometric_identity_priors"))
    parser.add_argument("--min-cv", type=float, default=0.03)
    parser.add_argument("--min-std", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(build_priors(args.profiles, args.output, args.min_cv, args.min_std), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

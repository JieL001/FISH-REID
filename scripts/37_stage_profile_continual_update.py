from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import write_json


def _read_csv(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _copy_rows_to_reference(
    rows: list[dict[str, Any]],
    reference_root: Path,
    id_field: str,
    max_samples_per_id: int,
    allow_unknown_id: bool = False,
) -> dict[str, list[str]]:
    copied: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        fish_id = str(row.get(id_field, "")).strip()
        if not fish_id or (not allow_unknown_id and fish_id.upper() == "UNKNOWN"):
            continue
        if len(copied[fish_id]) >= max_samples_per_id:
            continue
        crop = Path(str(row.get("crop", "")))
        if not crop.exists():
            continue
        target_dir = reference_root / fish_id
        target_dir.mkdir(parents=True, exist_ok=True)
        obs = str(row.get("observation_id", crop.stem)).replace(" ", "_")
        target = target_dir / f"{fish_id}_{obs}{crop.suffix.lower() or '.jpg'}"
        if not target.exists():
            shutil.copy2(crop, target)
        copied[fish_id].append(str(target))
    return dict(copied)


def _resolve_unknown_identity(row: dict[str, Any], new_id: str | None, use_source_fish_id: bool) -> str:
    if use_source_fish_id and row.get("source_fish_id"):
        return str(row["source_fish_id"]).strip()
    if new_id:
        return new_id
    return ""


def _load_review_decisions(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    decisions: dict[str, str] = {}
    for row in _read_csv(path):
        decision = str(row.get("decision", "")).strip().lower()
        if decision != "enroll_new":
            continue
        observation_id = str(row.get("observation_id", "")).strip()
        new_id = str(row.get("new_id", "")).strip()
        if observation_id and new_id:
            decisions[observation_id] = new_id
    return decisions


def stage_profile_continual_update(
    profiles_dir: str | Path,
    dataset: str | Path,
    run_dir: str | Path,
    max_new_samples: int = 20,
    max_old_samples_per_id: int = 12,
    new_id: str | None = None,
    review_decisions: str | Path | None = None,
    use_source_fish_id_for_demo: bool = False,
    include_old_identity_samples: bool = True,
) -> dict[str, Any]:
    profiles_dir = Path(profiles_dir)
    dataset = Path(dataset)
    run_dir = Path(run_dir)
    reference_root = dataset / "reference_crops"
    reference_root.mkdir(parents=True, exist_ok=True)
    jobs_dir = run_dir / "continual_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    unknown_rows = _read_csv(profiles_dir / "unknown_enrollment_queue.csv")
    old_rows = _read_csv(profiles_dir / "continual_learning_candidates.csv")
    reviewed_new_ids = _load_review_decisions(review_decisions)

    by_new_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unknown_rows:
        obs_id = str(row.get("observation_id", "")).strip()
        resolved = reviewed_new_ids.get(obs_id) or _resolve_unknown_identity(row, new_id, use_source_fish_id_for_demo)
        if not resolved:
            continue
        if len(by_new_id[resolved]) < max_new_samples:
            by_new_id[resolved].append(row)

    # The helper below expects the chosen ID to already be in the row. Keep this
    # explicit so reviewed identities and demo source identities follow the same
    # path.
    staged_unknown_rows: list[dict[str, Any]] = []
    for resolved_id, rows in by_new_id.items():
        for row in rows:
            copied_row = dict(row)
            copied_row["_resolved_new_id"] = resolved_id
            staged_unknown_rows.append(copied_row)
    new_copied = _copy_rows_to_reference(
        staged_unknown_rows,
        reference_root=reference_root,
        id_field="_resolved_new_id",
        max_samples_per_id=max_new_samples,
        allow_unknown_id=True,
    )

    old_copied: dict[str, list[str]] = {}
    if include_old_identity_samples:
        old_copied = _copy_rows_to_reference(
            old_rows,
            reference_root=reference_root,
            id_field="reid_id",
            max_samples_per_id=max_old_samples_per_id,
        )

    now = int(time.time())
    job_path = jobs_dir / f"profile_continual_job_{now}.json"
    job = {
        "reference_root": str(reference_root),
        "created_at": now,
        "source": "identity_profiles",
        "profiles_dir": str(profiles_dir),
        "new_identities": {
            fish_id: {
                "status": "reviewed_enrolled",
                "samples": samples,
                "sample_count": len(samples),
            }
            for fish_id, samples in sorted(new_copied.items())
        },
        "old_identity_samples": {
            fish_id: {
                "status": "reviewed_old_identity_samples",
                "samples": samples,
                "sample_count": len(samples),
            }
            for fish_id, samples in sorted(old_copied.items())
        },
        "recommended_action": "rebuild_gallery_now_and_schedule_cadl_clipreid_finetune",
    }
    write_json(job_path, job)
    summary = {
        "job": str(job_path),
        "reference_root": str(reference_root),
        "unknown_queue_rows": len(unknown_rows),
        "review_decision_rows_used": len(reviewed_new_ids),
        "continual_candidate_rows": len(old_rows),
        "new_identities_staged": {k: len(v) for k, v in sorted(new_copied.items())},
        "old_identities_staged": {k: len(v) for k, v in sorted(old_copied.items())},
        "apply_next": f"python scripts/14_apply_continual_job.py --job {job_path} --model-dir models",
    }
    write_json(run_dir / "profile_continual_update_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a continual-learning job from identity profile review queues."
    )
    parser.add_argument("--profiles-dir", default=str(ROOT / "outputs/identity_profiles"))
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--run-dir", default=str(ROOT / "outputs/deploy_inference"))
    parser.add_argument("--new-id", default=None)
    parser.add_argument("--review-decisions", default=None)
    parser.add_argument("--max-new-samples", type=int, default=20)
    parser.add_argument("--max-old-samples-per-id", type=int, default=12)
    parser.add_argument("--use-source-fish-id-for-demo", action="store_true")
    parser.add_argument("--no-old-identity-samples", action="store_true")
    args = parser.parse_args()
    summary = stage_profile_continual_update(
        profiles_dir=args.profiles_dir,
        dataset=args.dataset,
        run_dir=args.run_dir,
        max_new_samples=args.max_new_samples,
        max_old_samples_per_id=args.max_old_samples_per_id,
        new_id=args.new_id,
        review_decisions=args.review_decisions,
        use_source_fish_id_for_demo=args.use_source_fish_id_for_demo,
        include_old_identity_samples=not args.no_old_identity_samples,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

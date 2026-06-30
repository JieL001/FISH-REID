from __future__ import annotations

import shutil
import time
from pathlib import Path

from .utils import read_json, write_json


class EnrollmentManager:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.inbox = self.run_dir / "open_set_inbox"
        self.registry_path = self.run_dir / "identity_registry.json"
        if self.registry_path.exists():
            self.registry = read_json(self.registry_path)
        else:
            self.registry = {"identities": {}, "events": []}

    def collect_unknown(self, crop_path: Path, result: dict) -> None:
        self.inbox.mkdir(parents=True, exist_ok=True)
        target = self.inbox / crop_path.name
        if crop_path.exists() and not target.exists():
            shutil.copy2(crop_path, target)
        event = {
            "type": "unknown_detected",
            "crop": str(target),
            "score": result.get("score"),
            "frame_id": result.get("frame_id"),
            "time": int(time.time()),
        }
        self.registry["events"].append(event)
        self._save()

    def enroll(self, new_id: str, reference_root: str | Path, max_samples: int = 20) -> dict:
        reference_root = Path(reference_root)
        target_dir = reference_root / new_id
        target_dir.mkdir(parents=True, exist_ok=True)
        samples = sorted(self.inbox.glob("*.jpg"))[:max_samples]
        copied = []
        for sample in samples:
            target = target_dir / f"{new_id}_{sample.name}"
            shutil.copy2(sample, target)
            copied.append(str(target))
        self.registry["identities"][new_id] = {
            "status": "enrolled",
            "samples": copied,
            "time": int(time.time()),
        }
        self.registry["events"].append({"type": "identity_enrolled", "fish_id": new_id, "samples": len(copied)})
        self._save()
        return {"new_id": new_id, "samples": copied}

    def create_continual_job(self, reference_root: str | Path) -> Path:
        jobs_dir = self.run_dir / "continual_jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_path = jobs_dir / f"continual_job_{int(time.time())}.json"
        enrolled = {
            fish_id: data
            for fish_id, data in self.registry.get("identities", {}).items()
            if data.get("status") == "enrolled"
        }
        write_json(
            job_path,
            {
                "reference_root": str(reference_root),
                "new_identities": enrolled,
                "recommended_action": "fine_tune_reid_and_rebuild_gallery",
                "created_at": int(time.time()),
            },
        )
        return job_path

    def _save(self) -> None:
        write_json(self.registry_path, self.registry)


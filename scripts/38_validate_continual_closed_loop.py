from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json


def _load(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return read_json(path)


def _ids(summary: dict[str, Any]) -> list[str]:
    ids = []
    for row in summary.get("top_identities", []):
        identity = str(row.get("reid_id", ""))
        if identity and identity.upper() != "UNKNOWN":
            ids.append(identity)
    return sorted(ids)


def build_report(before: dict[str, Any], after: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    before_unknown = int(before.get("unknown_observations", 0))
    after_unknown = int(after.get("unknown_observations", 0))
    before_known = int(before.get("known_observations", 0))
    after_known = int(after.get("known_observations", 0))
    before_ids = _ids(before)
    after_ids = _ids(after)
    new_ids = sorted(set(after_ids) - set(before_ids))
    enrolled = sorted(update.get("new_identities_from_job", []))
    return {
        "before": {
            "known_observations": before_known,
            "unknown_observations": before_unknown,
            "identities": before_ids,
        },
        "after": {
            "known_observations": after_known,
            "unknown_observations": after_unknown,
            "identities": after_ids,
        },
        "delta": {
            "known_observations": after_known - before_known,
            "unknown_observations": after_unknown - before_unknown,
            "new_identities": new_ids,
        },
        "continual_update": {
            "job": update.get("job"),
            "gallery": update.get("gallery"),
            "new_identities_from_job": enrolled,
            "samples_per_identity": update.get("samples_per_identity", {}),
        },
        "closed_loop_pass": before_unknown > 0 and after_unknown == 0 and set(enrolled).issubset(set(after_ids)),
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    status = "PASS" if report["closed_loop_pass"] else "CHECK_REQUIRED"
    lines = [
        "# Continual Closed-Loop Validation",
        "",
        f"Status: **{status}**",
        "",
        "## Before Continual Update",
        "",
        f"- Known observations: {report['before']['known_observations']}",
        f"- Unknown observations: {report['before']['unknown_observations']}",
        f"- Known identities: {', '.join(report['before']['identities'])}",
        "",
        "## After Continual Update",
        "",
        f"- Known observations: {report['after']['known_observations']}",
        f"- Unknown observations: {report['after']['unknown_observations']}",
        f"- Known identities: {', '.join(report['after']['identities'])}",
        "",
        "## Change",
        "",
        f"- Known observation delta: {report['delta']['known_observations']:+d}",
        f"- Unknown observation delta: {report['delta']['unknown_observations']:+d}",
        f"- New identities recognized after update: {', '.join(report['delta']['new_identities']) or 'none'}",
        "",
        "## Continual Update",
        "",
        f"- Job: `{report['continual_update']['job']}`",
        f"- Gallery: `{report['continual_update']['gallery']}`",
        f"- New identities from job: {', '.join(report['continual_update']['new_identities_from_job']) or 'none'}",
        "- Samples per identity:",
    ]
    for identity, count in sorted(report["continual_update"]["samples_per_identity"].items()):
        lines.append(f"  - {identity}: {count}")
    lines.append("")
    lines.append("This validates the engineering loop: unknown fish crops are staged, reviewed into a new identity, the gallery is rebuilt, the deployment bundle is refreshed, and the same data can be inferred again with the new identity recognized.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_closed_loop(
    before_summary: str | Path,
    after_summary: str | Path,
    update_report: str | Path,
    output: str | Path,
) -> dict[str, Any]:
    before = _load(before_summary)
    after = _load(after_summary)
    update = _load(update_report)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = build_report(before, after, update)
    write_json(output / "continual_closed_loop_report.json", report)
    write_markdown(output / "continual_closed_loop_report.md", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate before/after behavior of profile-driven continual update.")
    parser.add_argument(
        "--before-summary",
        default=str(ROOT / "outputs/identity_observations/identity_measurement_observations_summary.json"),
    )
    parser.add_argument(
        "--after-summary",
        default=str(ROOT / "outputs/identity_observations_after_continual/identity_measurement_observations_summary.json"),
    )
    parser.add_argument("--update-report", default=str(ROOT / "models/continual_update_report.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/closed_loop_validation"))
    args = parser.parse_args()
    report = validate_closed_loop(args.before_summary, args.after_summary, args.update_report, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

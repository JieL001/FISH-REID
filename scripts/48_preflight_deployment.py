from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json, write_json

sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module


def _run_json_command(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return read_json(path)


def _status_from_checks(checks: list[dict[str, Any]]) -> str:
    if any(item["status"] == "fail" for item in checks):
        return "fail"
    if any(item["status"] == "review" for item in checks):
        return "review"
    return "pass"


def _add_check(checks: list[dict[str, Any]], name: str, status: str, detail: str, evidence: Any = None) -> None:
    checks.append({"name": name, "status": status, "detail": detail, "evidence": evidence})


def preflight(
    dataset: str | Path | None,
    bundle: str | Path,
    results: str | Path | None,
    output: str | Path,
    skip_dataset_validation: bool = False,
    low_score_threshold: float = 0.88,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = Path(bundle)
    checks: list[dict[str, Any]] = []

    readiness = _run_json_command([sys.executable, "scripts/check_project_readiness.py"])
    _add_check(
        checks,
        "project_readiness",
        "pass" if not readiness.get("required_files_missing") and not readiness.get("external_path_hits") else "fail",
        "Required files and external-path scan",
        {
            "missing": readiness.get("required_files_missing"),
            "external_path_hits": readiness.get("external_path_hits"),
            "standalone_engineering_flow": readiness.get("standalone_engineering_flow"),
        },
    )

    dataset_report = {}
    if dataset and not skip_dataset_validation:
        validate_mod = import_module("20_validate_dataset")
        dataset_report = validate_mod.validate_dataset(dataset, output / "dataset_validation_report.json")
        if dataset_report.get("valid") and dataset_report.get("deployment_ready"):
            status = "pass"
        elif dataset_report.get("valid"):
            status = "review"
        else:
            status = "fail"
        _add_check(
            checks,
            "dataset_validation",
            status,
            "Dataset structure and annotation readiness",
            {
                "valid": dataset_report.get("valid"),
                "deployment_ready": dataset_report.get("deployment_ready"),
                "reid_training_ready": dataset_report.get("reid_training_ready"),
                "measurement_training_ready": dataset_report.get("measurement_training_ready"),
                "errors": dataset_report.get("errors"),
                "warnings": dataset_report.get("warnings"),
            },
        )
    elif dataset:
        _add_check(checks, "dataset_validation", "review", "Dataset validation skipped by request")
    else:
        _add_check(checks, "dataset_validation", "review", "No dataset supplied; only bundle/project checks were run")

    deployment_config = _read_optional_json(bundle / "deployment_config.json")
    reid_gallery = _read_optional_json(bundle / "reid_gallery.json")
    measurement_calibration = _read_optional_json(bundle / "measurement_calibration.json")
    bundle_missing = [
        str(path.name)
        for path in [bundle / "deployment_config.json", bundle / "reid_gallery.json", bundle / "measurement_calibration.json"]
        if not path.exists()
    ]
    _add_check(
        checks,
        "deployment_bundle",
        "fail" if bundle_missing else "pass",
        "Deployment bundle required files",
        {
            "bundle": str(bundle),
            "missing": bundle_missing,
            "gallery_id_count": len(reid_gallery.get("fish_ids", [])) if reid_gallery else 0,
            "measurement_keys": sorted(measurement_calibration.keys()) if measurement_calibration else [],
            "bundle_version": deployment_config.get("bundle_version") if deployment_config else None,
        },
    )

    if reid_gallery and len(reid_gallery.get("fish_ids", [])) < 1:
        _add_check(checks, "gallery_content", "fail", "ReID gallery has no identities")
    elif reid_gallery:
        threshold_calibration = reid_gallery.get("threshold_calibration")
        _add_check(
            checks,
            "gallery_content",
            "pass",
            "ReID gallery identities available",
            {
                "fish_ids": reid_gallery.get("fish_ids", [])[:20],
                "threshold": reid_gallery.get("threshold"),
                "threshold_calibrated": bool(threshold_calibration),
            },
        )

    if results:
        audit_mod = import_module("47_audit_production_inference")
        audit_report = audit_mod.audit_results(
            results=results,
            output=output / "production_inference_audit",
            low_score_threshold=low_score_threshold,
        )
        _add_check(
            checks,
            "production_inference_audit",
            audit_report.get("status", "fail"),
            "Result quality audit",
            {
                "frames": audit_report.get("frames"),
                "instances": audit_report.get("instances"),
                "unknown_observations": audit_report.get("unknown_observations"),
                "low_confidence_observations": audit_report.get("low_confidence_observations"),
                "duplicate_id_issues": audit_report.get("duplicate_id_issues"),
                "missing_geometry_issues": audit_report.get("missing_geometry_issues"),
                "measurement_outlier_issues": audit_report.get("measurement_outlier_issues"),
                "report_md": audit_report.get("report_md"),
            },
        )
    else:
        _add_check(checks, "production_inference_audit", "review", "No results directory supplied; inference QA not run")

    report = {
        "project_root": str(ROOT),
        "dataset": str(dataset) if dataset else None,
        "bundle": str(bundle),
        "results": str(results) if results else None,
        "overall_status": _status_from_checks(checks),
        "checks": checks,
        "ready_for_demo_or_submission": _status_from_checks(checks) == "pass",
    }
    write_json(output / "preflight_deployment_report.json", report)
    _write_markdown(output / "preflight_deployment_report.md", report)
    return report


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Deployment Preflight Report",
        "",
        f"- Overall status: **{report['overall_status']}**",
        f"- Dataset: `{report.get('dataset')}`",
        f"- Bundle: `{report.get('bundle')}`",
        f"- Results: `{report.get('results')}`",
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- **{check['status']}** `{check['name']}`: {check['detail']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset")
    parser.add_argument("--bundle", default=str(ROOT / "deploy_bundle"))
    parser.add_argument("--results")
    parser.add_argument("--output", default=str(ROOT / "outputs/deployment_preflight"))
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--low-score-threshold", type=float, default=0.88)
    args = parser.parse_args()
    print(
        json.dumps(
            preflight(
                dataset=args.dataset,
                bundle=args.bundle,
                results=args.results,
                output=args.output,
                skip_dataset_validation=args.skip_dataset_validation,
                low_score_threshold=args.low_score_threshold,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
WEIGHT_SUFFIXES = {".pth", ".pt", ".onnx", ".engine", ".trt"}
CONFIG_SUFFIXES = {".py", ".yml", ".yaml"}
MASK_DIR_NAMES = {
    "segmentationclass",
    "segmentationclasspng",
    "segmentationobject",
    "masks",
    "mask",
    "annotations",
}
IMAGE_DIR_NAMES = {"images", "jpegimages", "img", "image"}


def safe_dataset_name(path: Path) -> str:
    name = "_".join(part for part in path.parts[-3:] if part)
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    return cleaned.strip("_")[:80] or "imported_measurement_dataset"


def read_json_maybe(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return None


def is_coco_like(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("images"), list)
        and isinstance(payload.get("annotations"), list)
    )


def image_files_under(path: Path, limit: int | None = None) -> list[Path]:
    if not path.exists():
        return []
    found: list[Path] = []
    for p in path.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            found.append(p)
            if limit is not None and len(found) >= limit:
                break
    return found


def find_image_root_for_coco(coco_path: Path, payload: dict[str, Any]) -> tuple[str | None, int, int]:
    images = payload.get("images", [])
    sample_names = [str(row.get("file_name", "")) for row in images[:30] if row.get("file_name")]
    candidates = [
        coco_path.parent,
        coco_path.parent.parent,
        coco_path.parent / "images",
        coco_path.parent.parent / "images",
        coco_path.parent / "JPEGImages",
        coco_path.parent.parent / "JPEGImages",
    ]
    best_root: Path | None = None
    best_hits = -1
    for root in candidates:
        hits = 0
        for name in sample_names:
            if (root / name).exists() or (root / Path(name).name).exists():
                hits += 1
        if hits > best_hits:
            best_root = root
            best_hits = hits
    total_images = len(images)
    if best_root is None or best_hits <= 0:
        return None, best_hits, total_images
    return str(best_root), best_hits, total_images


def detect_coco(path: Path) -> dict[str, Any] | None:
    payload = read_json_maybe(path)
    if not is_coco_like(payload):
        return None
    categories = payload.get("categories", []) or []
    annotations = payload.get("annotations", []) or []
    images = payload.get("images", []) or []
    image_root, matched_samples, total_images = find_image_root_for_coco(path, payload)
    category_names = [
        str(cat.get("name", cat.get("id")))
        for cat in categories
        if isinstance(cat, dict)
    ]
    segmentation_count = sum(1 for ann in annotations if isinstance(ann, dict) and ann.get("segmentation"))
    bbox_count = sum(1 for ann in annotations if isinstance(ann, dict) and ann.get("bbox"))
    command = None
    if image_root:
        output_name = safe_dataset_name(path.with_suffix(""))
        command = (
            "python scripts/81_import_coco_to_open_cohort.py "
            f"--coco-json \"{path}\" "
            f"--image-root \"{image_root}\" "
            f"--output data/{output_name} "
            "--id-mode category"
        )
    return {
        "path": str(path),
        "images": len(images),
        "annotations": len(annotations),
        "categories": category_names,
        "bbox_annotations": bbox_count,
        "segmentation_annotations": segmentation_count,
        "candidate_image_root": image_root,
        "matched_sample_images": matched_samples,
        "total_declared_images": total_images,
        "recommended_import_command": command,
        "identity_warning": "COCO category labels are not individual fish IDs. Use --identity-regex or edit annotations before real identity claims.",
    }


def detect_segmentation_dataset(path: Path) -> dict[str, Any] | None:
    if not path.is_dir():
        return None
    children = {child.name.lower(): child for child in path.iterdir() if child.is_dir()}
    image_dir = None
    mask_dir = None
    for name, child in children.items():
        if name in IMAGE_DIR_NAMES:
            image_dir = child
        if name in MASK_DIR_NAMES:
            mask_dir = child
    if not image_dir or not mask_dir:
        return None
    images = image_files_under(image_dir)
    masks = image_files_under(mask_dir)
    if not images or not masks:
        return None
    return {
        "path": str(path),
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir),
        "images": len(images),
        "masks": len(masks),
        "use": "semantic/part mask source for measurement backend or future mask-to-instance conversion; not directly an identity dataset.",
    }


def file_rows(root: Path, suffixes: set[str], limit: int = 200) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in suffixes:
            rows.append({"path": str(p), "size_mb": round(p.stat().st_size / (1024 * 1024), 3)})
            if len(rows) >= limit:
                break
    return rows


def discover_assets(root: str | Path, output: str | Path) -> dict[str, Any]:
    root = Path(root)
    output = Path(output)
    if not root.exists():
        raise FileNotFoundError(root)

    coco_candidates: list[dict[str, Any]] = []
    segmentation_candidates: list[dict[str, Any]] = []
    json_errors = 0
    extension_counts: Counter[str] = Counter()

    for p in root.rglob("*"):
        if p.is_file():
            extension_counts[p.suffix.lower() or "<none>"] += 1
            if p.suffix.lower() == ".json":
                candidate = detect_coco(p)
                if candidate:
                    coco_candidates.append(candidate)
                elif read_json_maybe(p) is None:
                    json_errors += 1
        elif p.is_dir():
            candidate = detect_segmentation_dataset(p)
            if candidate:
                segmentation_candidates.append(candidate)

    videos = file_rows(root, VIDEO_SUFFIXES)
    weights = file_rows(root, WEIGHT_SUFFIXES)
    config_rows = [
        row
        for row in file_rows(root, CONFIG_SUFFIXES, limit=500)
        if any(token in row["path"].lower() for token in ["rtmdet", "seaformer", "dongxing", "crucian", "tilapia"])
    ][:120]

    importable_coco = [row for row in coco_candidates if row.get("recommended_import_command")]
    summary = {
        "root": str(root),
        "output": str(output),
        "extension_counts_top20": dict(extension_counts.most_common(20)),
        "coco_candidates": coco_candidates,
        "importable_coco_count": len(importable_coco),
        "segmentation_candidates": segmentation_candidates,
        "videos": videos[:80],
        "weights": weights[:80],
        "fish_related_configs": config_rows,
        "json_parse_errors": json_errors,
        "next_actions": [
            "Run one recommended_import_command for the most relevant COCO candidate.",
            "Then run: python scripts/78_validate_open_cohort_study.py --dataset data/<imported_dataset>",
            "If only pseudo IDs are available, collect or recover stable individual IDs before making real open-cohort claims.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "measurement_asset_discovery.json", summary)
    write_csv(
        output / "coco_candidates.csv",
        [
            {
                "path": row["path"],
                "images": row["images"],
                "annotations": row["annotations"],
                "categories": ";".join(row["categories"]),
                "candidate_image_root": row["candidate_image_root"] or "",
                "matched_sample_images": row["matched_sample_images"],
                "recommended_import_command": row["recommended_import_command"] or "",
            }
            for row in coco_candidates
        ],
    )
    write_csv(
        output / "segmentation_candidates.csv",
        [
            {
                "path": row["path"],
                "image_dir": row["image_dir"],
                "mask_dir": row["mask_dir"],
                "images": row["images"],
                "masks": row["masks"],
            }
            for row in segmentation_candidates
        ],
    )
    write_csv(output / "weights.csv", weights)
    write_csv(output / "videos.csv", videos)
    write_markdown(output / "measurement_asset_discovery.md", summary)
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Measurement asset discovery",
        "",
        f"- Root: `{summary['root']}`",
        f"- COCO candidates: `{len(summary['coco_candidates'])}`",
        f"- Importable COCO candidates: `{summary['importable_coco_count']}`",
        f"- Segmentation candidates: `{len(summary['segmentation_candidates'])}`",
        f"- Videos found: `{len(summary['videos'])}`",
        f"- Weights found: `{len(summary['weights'])}`",
        "",
        "## Recommended COCO imports",
        "",
    ]
    importable = [row for row in summary["coco_candidates"] if row.get("recommended_import_command")]
    if importable:
        for idx, row in enumerate(importable[:20], start=1):
            lines.extend(
                [
                    f"### Candidate {idx}",
                    "",
                    f"- JSON: `{row['path']}`",
                    f"- Images: `{row['images']}`",
                    f"- Annotations: `{row['annotations']}`",
                    f"- Categories: `{', '.join(row['categories'])}`",
                    "",
                    "```powershell",
                    row["recommended_import_command"],
                    "```",
                    "",
                    "Important: add `--identity-regex` if filenames/folders contain true individual IDs.",
                    "",
                ]
            )
    else:
        lines.append("No importable COCO candidate with matched image root was found.")
    lines.extend(["", "## Segmentation or mask datasets", ""])
    for row in summary["segmentation_candidates"][:30]:
        lines.append(f"- `{row['path']}`: {row['images']} images, {row['masks']} masks")
    lines.extend(["", "## Scope guardrail", ""])
    lines.append(
        "Detection, segmentation, or species/category labels are not individual identity labels. "
        "Use these assets to train/strengthen measurement backends or to create pipeline demos. "
        "For real open-cohort identity claims, the imported dataset must pass "
        "`scripts/78_validate_open_cohort_study.py` with stable individual IDs, sessions, "
        "tracklets, and new/retired cohort events."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Root directory to scan.")
    parser.add_argument("--output", default=str(ROOT / "outputs/measurement_asset_discovery"))
    args = parser.parse_args()
    summary = discover_assets(args.root, args.output)
    console_summary = {
        "output": summary["output"],
        "coco_candidates": len(summary["coco_candidates"]),
        "importable_coco_count": summary["importable_coco_count"],
        "segmentation_candidates": len(summary["segmentation_candidates"]),
        "videos": len(summary["videos"]),
        "weights": len(summary["weights"]),
        "fish_related_configs": len(summary["fish_related_configs"]),
    }
    # Keep stdout ASCII-safe for Windows conda run; full Unicode paths are in output files.
    print(json.dumps(console_summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

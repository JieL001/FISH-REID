from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import list_images, write_json


def _clean_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _copy_images(image_dir: Path, output: Path, camera_id: str, overwrite: bool) -> dict:
    images_out = output / "images"
    _clean_dir(images_out, overwrite)
    records = []
    for idx, src in enumerate(list_images(image_dir)):
        dst_name = f"{camera_id}_image_{idx:08d}{src.suffix.lower()}"
        dst = images_out / dst_name
        shutil.copy2(src, dst)
        records.append(
            {
                "source": str(src),
                "image": dst_name,
                "camera_id": camera_id,
                "frame_id": idx,
                "source_type": "image",
            }
        )
    return {
        "source": str(image_dir),
        "source_type": "image_dir",
        "camera_id": camera_id,
        "saved_frames": len(records),
        "images": str(images_out),
        "records": records,
    }


def _extract_video(video: Path, output: Path, camera_id: str, every: int, overwrite: bool) -> dict:
    images_out = output / "images"
    _clean_dir(images_out, overwrite)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    records = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % max(every, 1) == 0:
            name = f"{camera_id}_frame_{frame_idx:08d}.jpg"
            cv2.imwrite(str(images_out / name), frame)
            records.append(
                {
                    "source": str(video),
                    "image": name,
                    "camera_id": camera_id,
                    "frame_id": frame_idx,
                    "source_type": "video",
                    "source_fps": fps,
                }
            )
        frame_idx += 1
    cap.release()
    return {
        "source": str(video),
        "source_type": "video",
        "camera_id": camera_id,
        "fps": fps,
        "source_frames": total,
        "sampling_interval": every,
        "saved_frames": len(records),
        "images": str(images_out),
        "records": records,
    }


def prepare_inputs(
    output: str | Path,
    image_dir: str | Path | None = None,
    video: str | Path | None = None,
    camera_id: str = "c1",
    every: int = 1,
    overwrite: bool = False,
) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if bool(image_dir) == bool(video):
        raise ValueError("Provide exactly one of --image-dir or --video.")
    if image_dir:
        manifest = _copy_images(Path(image_dir), output, camera_id, overwrite)
    else:
        manifest = _extract_video(Path(video), output, camera_id, every, overwrite)
    manifest["dataset_root"] = str(output)
    manifest["measurement_requirement"] = (
        "Run with a production measurement backend or place external measurement JSON "
        "outputs in the deployment bundle before joint ReID inference."
    )
    write_json(output / "inference_input_manifest.json", manifest)
    return {k: v for k, v in manifest.items() if k != "records"} | {"records": len(manifest["records"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "data/inference_inputs"))
    parser.add_argument("--image-dir")
    parser.add_argument("--video")
    parser.add_argument("--camera-id", default="c1")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(
        prepare_inputs(
            output=args.output,
            image_dir=args.image_dir,
            video=args.video,
            camera_id=args.camera_id,
            every=args.every,
            overwrite=args.overwrite,
        )
    )


if __name__ == "__main__":
    main()

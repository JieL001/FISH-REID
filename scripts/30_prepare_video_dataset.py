from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import write_json


def extract_video(video: str | Path, output: str | Path, every: int = 1, camera_id: str = "c1") -> dict:
    video = Path(video)
    output = Path(output)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    saved = 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % max(every, 1) == 0:
            name = f"{camera_id}_frame_{frame_idx:08d}.jpg"
            cv2.imwrite(str(image_dir / name), frame)
            saved += 1
        frame_idx += 1
    cap.release()
    manifest = {
        "source_video": str(video),
        "camera_id": camera_id,
        "fps": fps,
        "source_frames": total,
        "sampling_interval": every,
        "saved_frames": saved,
        "images": str(image_dir),
        "annotation_note": "Add annotations/ or a production measurement backend before running joint inference.",
    }
    write_json(output / "video_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default=str(ROOT / "data/video_dataset"))
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--camera-id", default="c1")
    args = parser.parse_args()
    print(extract_video(args.video, args.output, args.every, args.camera_id))


if __name__ == "__main__":
    main()

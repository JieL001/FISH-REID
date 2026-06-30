from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import list_images


def render_video(frames_dir: str | Path, output: str | Path, fps: float = 12.0) -> dict:
    frames = list_images(frames_dir)
    if not frames:
        raise RuntimeError(f"No visualization frames found under {frames_dir}")
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise RuntimeError(f"Cannot read first frame: {frames[0]}")
    h, w = first.shape[:2]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    written = 0
    for frame_path in frames:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(frame)
        written += 1
    writer.release()
    return {"video": str(output), "frames": written, "fps": fps}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", default=str(ROOT / "outputs/deploy_inference/visualizations"))
    parser.add_argument("--output", default=str(ROOT / "outputs/deploy_inference/result_video.mp4"))
    parser.add_argument("--fps", type=float, default=12.0)
    args = parser.parse_args()
    print(render_video(args.frames, args.output, args.fps))


if __name__ == "__main__":
    main()

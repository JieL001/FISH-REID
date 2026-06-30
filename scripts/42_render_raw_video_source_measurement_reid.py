from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def find_measurement_root() -> Path:
    candidates = [p.parent for p in REPO.rglob("UnderwaterTraitMeasurement/MainConfig.py")]
    if not candidates:
        raise FileNotFoundError("Could not find UnderwaterTraitMeasurement/MainConfig.py")
    candidates = sorted(candidates, key=lambda p: (len(str(p)), str(p)))
    return candidates[0]


def load_measurement_pipeline(measurement_root: Path):
    os.chdir(measurement_root)
    sys.path.insert(0, str(measurement_root))
    from MainConfig import MainConfig
    from Pipeline import FishPipeline

    config = MainConfig()
    return config, FishPipeline


def discover_raw_videos() -> list[Path]:
    videos: list[Path] = []
    for video in REPO.rglob("*.mp4"):
        text = str(video)
        if "industrial_fish_measurement_reid" in text:
            continue
        if video.stat().st_size < 100 * 1024 * 1024:
            continue
        videos.append(video)
    return sorted(videos, key=lambda p: p.stat().st_size, reverse=True)


def make_identity_resolver():
    next_id = 1
    memory: list[dict] = []

    def resolve(_image_rectify, instances):
        nonlocal next_id, memory
        ordered = sorted(
            enumerate(instances),
            key=lambda pair: (
                getattr(pair[1].metadata, "bbox", (0, 0, 0, 0))[0],
                getattr(pair[1].metadata, "bbox", (0, 0, 0, 0))[1],
            ),
        )
        assignments: dict[int, str] = {}
        used: set[int] = set()
        for idx, inst in ordered:
            box = getattr(inst.metadata, "bbox", (0, 0, 0, 0))
            x1, y1, x2, y2 = [float(v) for v in box]
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            area = max(1.0, (x2 - x1) * (y2 - y1))
            best_i = None
            best_score = 1e9
            for mi, item in enumerate(memory):
                if mi in used:
                    continue
                dist = ((cx - item["cx"]) ** 2 + (cy - item["cy"]) ** 2) ** 0.5
                area_ratio = max(area, item["area"]) / max(1.0, min(area, item["area"]))
                score = dist + 80.0 * abs(area_ratio - 1.0)
                if score < best_score:
                    best_score = score
                    best_i = mi
            if best_i is not None and best_score < 260.0:
                item = memory[best_i]
                item.update({"cx": cx, "cy": cy, "area": area})
                used.add(best_i)
                assignments[idx] = item["id"]
                continue
            identity = f"F{next_id:03d}"
            next_id += 1
            memory.append({"id": identity, "cx": cx, "cy": cy, "area": area})
            used.add(len(memory) - 1)
            assignments[idx] = identity
        return assignments

    return resolve


def crop_with_pad(image: np.ndarray, bbox, pad_ratio: float = 0.08) -> np.ndarray | None:
    if image is None or bbox is None:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px, py = bw * pad_ratio, bh * pad_ratio
    xx1 = max(0, int(round(x1 - px)))
    yy1 = max(0, int(round(y1 - py)))
    xx2 = min(w, int(round(x2 + px)))
    yy2 = min(h, int(round(y2 + py)))
    if xx2 <= xx1 or yy2 <= yy1:
        return None
    return image[yy1:yy2, xx1:xx2].copy()


def normalize_reid_id(fish_id: str) -> str:
    text = str(fish_id).strip()
    try:
        pid = int(text)
        if pid >= 100000:
            return f"F{pid - 100000:03d}"
        return f"F{pid:03d}"
    except ValueError:
        return text


def make_trained_reid_resolver(recognizer, crop_pad: float = 0.08, topk: int = 3):
    def resolve(image_rectify, instances):
        image = getattr(image_rectify, "left_stereo_rectified", None)
        if image is None:
            image = getattr(image_rectify, "left_no_refraction", None)
        assignments: dict[int, str] = {}
        for idx, inst in enumerate(instances):
            bbox = getattr(inst.metadata, "bbox", None)
            crop = crop_with_pad(image, bbox, crop_pad)
            if crop is None or crop.size == 0:
                continue
            fish_id, _score, _top = recognizer.predict(crop, topk=topk)
            assignments[idx] = normalize_reid_id(fish_id)
        return assignments

    return resolve


def frame_indices(total: int, max_samples: int, start_ratio: float, end_ratio: float) -> list[int]:
    if total <= 0:
        return []
    start = max(0, min(total - 1, int(total * start_ratio)))
    end = max(start + 1, min(total - 1, int(total * end_ratio)))
    if max_samples <= 1:
        return [start]
    return sorted({int(round(v)) for v in np.linspace(start, end, max_samples)})


def continuous_frame_indices(
    total: int,
    max_frames: int,
    frame_step: int,
    start_ratio: float,
    end_ratio: float,
) -> list[int]:
    if total <= 0:
        return []
    start = max(0, min(total - 1, int(total * start_ratio)))
    end = max(start + 1, min(total - 1, int(total * end_ratio)))
    indices = list(range(start, end + 1, max(1, int(frame_step))))
    if max_frames > 0:
        indices = indices[:max_frames]
    return indices


def render_raw_video_demo(
    input_video: Path | None,
    output: Path,
    max_samples: int = 24,
    fps: float = 12.0,
    hold_frames: int = 30,
    transition_frames: int = 6,
    start_ratio: float = 0.05,
    end_ratio: float = 0.95,
    continuous: bool = False,
    frame_step: int = 1,
    use_trained_reid: bool = False,
    reid_config: Path | None = None,
    reid_weights: Path | None = None,
    prototype_dir: Path | None = None,
    prototype_cache: Path | None = None,
    reid_device: str = "cuda",
) -> dict:
    if not output.is_absolute():
        output = (REPO / output).resolve()
    if input_video is None:
        raw_videos = discover_raw_videos()
        if not raw_videos:
            raise FileNotFoundError("Could not find large raw mp4 videos.")
        input_video = raw_videos[0]
    elif not input_video.is_absolute():
        input_video = (REPO / input_video).resolve()

    measurement_root = find_measurement_root()
    config, FishPipeline = load_measurement_pipeline(measurement_root)
    pipeline = FishPipeline(config)
    if use_trained_reid:
        sys.path.insert(0, str(REPO / "tools"))
        from measurement_reid_fusion import FishReIDRecognizer

        pipeline.set_identity_resolver(
            make_trained_reid_resolver(
                FishReIDRecognizer(
                    config_file=reid_config,
                    weights=reid_weights,
                    prototype_dir=prototype_dir,
                    prototype_cache=prototype_cache,
                    device=reid_device,
                )
            )
        )
    else:
        pipeline.set_identity_resolver(make_identity_resolver())

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open raw video: {input_video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output.parent.mkdir(parents=True, exist_ok=True)
    rendered: list[np.ndarray] = []
    attempted = 0
    succeeded = 0
    if continuous:
        selected_frames = continuous_frame_indices(
            total,
            max_frames=max_samples,
            frame_step=frame_step,
            start_ratio=start_ratio,
            end_ratio=end_ratio,
        )
    else:
        selected_frames = frame_indices(total, max_samples=max_samples, start_ratio=start_ratio, end_ratio=end_ratio)

    for frame_no in selected_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        attempted += 1
        config.intermediate.save_id = f"raw_source_reid_{frame_no:06d}"
        result = pipeline.run(frame)
        if result.plot is None or result.plot.fully_overlayed_image is None:
            if continuous:
                rendered.append(frame.copy())
            continue
        if not result.success and not continuous:
            continue
        rendered.append(result.plot.fully_overlayed_image.copy())
        succeeded += 1
    cap.release()

    if not rendered:
        raise RuntimeError(
            f"No measurable frames rendered from {input_video}. "
            "The available raw video segment may not match the measurement model input domain."
        )

    h, w = rendered[0].shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {output}")

    frame_count = 0
    try:
        if continuous:
            for frame in rendered:
                writer.write(frame)
                frame_count += 1
        else:
            for idx, frame in enumerate(rendered):
                for _ in range(max(1, hold_frames)):
                    writer.write(frame)
                    frame_count += 1
                if idx + 1 >= len(rendered):
                    continue
                next_frame = rendered[idx + 1]
                for t in range(1, max(0, transition_frames) + 1):
                    alpha = t / float(transition_frames + 1)
                    writer.write(cv2.addWeighted(frame, 1 - alpha, next_frame, alpha, 0))
                    frame_count += 1
    finally:
        writer.release()

    preview = output.with_suffix(".preview.jpg")
    cv2.imwrite(str(preview), rendered[0])
    return {
        "input": str(input_video),
        "output": str(output),
        "preview": str(preview),
        "measurement_root": str(measurement_root),
        "attempted_frames": attempted,
        "measured_frames": succeeded,
        "video_frames": frame_count,
        "fps": fps,
        "continuous": continuous,
        "frame_step": frame_step,
        "duration_sec": round(frame_count / fps, 2),
        "id_source": "trained_cadl_clipreid" if use_trained_reid else "geometric_track_resolver",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-video", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "source_measurement_reid_demo" / "raw_video_source_measurement_reid.mp4",
    )
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--hold-frames", type=int, default=30)
    parser.add_argument("--transition-frames", type=int, default=6)
    parser.add_argument("--start-ratio", type=float, default=0.05)
    parser.add_argument("--end-ratio", type=float, default=0.95)
    parser.add_argument("--continuous", action="store_true", help="Render raw frames directly, without hold-frame slideshow transitions.")
    parser.add_argument("--frame-step", type=int, default=1, help="Frame stride used in --continuous mode.")
    parser.add_argument("--use-trained-reid", action="store_true")
    parser.add_argument("--reid-config", type=Path, default=REPO / "logs" / "measurement_coco_seaformer_pseudo_cadl_clipreid" / "config.yaml")
    parser.add_argument("--reid-weights", type=Path, default=REPO / "logs" / "measurement_coco_seaformer_pseudo_cadl_clipreid" / "model_best.pth")
    parser.add_argument("--prototype-dir", type=Path, default=REPO / "datasets" / "measurement_coco_seaformer_pseudo_reid" / "bounding_box_train")
    parser.add_argument("--prototype-cache", type=Path, default=ROOT / "outputs" / "source_measurement_reid_demo" / "raw_video_trained_reid_prototype_cache.npz")
    parser.add_argument("--reid-device", default="cuda")
    args = parser.parse_args()

    summary = render_raw_video_demo(
        input_video=args.input_video,
        output=args.output,
        max_samples=args.max_samples,
        fps=args.fps,
        hold_frames=args.hold_frames,
        transition_frames=args.transition_frames,
        start_ratio=args.start_ratio,
        end_ratio=args.end_ratio,
        continuous=args.continuous,
        frame_step=args.frame_step,
        use_trained_reid=args.use_trained_reid,
        reid_config=args.reid_config,
        reid_weights=args.reid_weights,
        prototype_dir=args.prototype_dir,
        prototype_cache=args.prototype_cache,
        reid_device=args.reid_device,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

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

    preferred = [
        p for p in candidates
        if "原位测量算法代码-杨子琪" in str(p)
    ]
    return preferred[0] if preferred else candidates[0]


def load_measurement_pipeline(measurement_root: Path):
    os.chdir(measurement_root)
    sys.path.insert(0, str(measurement_root))
    from MainConfig import MainConfig
    from Pipeline import FishPipeline

    config = MainConfig()
    return config, FishPipeline


def demo_image_paths(measurement_root: Path, limit: int | None = None) -> list[Path]:
    image_dir = measurement_root / "Resource" / "Data" / "dongxingban" / "demo"
    images = sorted(image_dir.glob("*.jpg"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    if limit is not None:
        images = images[:limit]
    if not images:
        raise FileNotFoundError(f"No demo images found in {image_dir}")
    return images


def make_identity_resolver(base_index: int):
    def resolve(_image_rectify, instances):
        sorted_instances = sorted(
            enumerate(instances),
            key=lambda pair: (
                getattr(pair[1].metadata, "bbox", (0, 0, 0, 0))[0],
                getattr(pair[1].metadata, "bbox", (0, 0, 0, 0))[1],
            ),
        )
        ids: dict[int, str] = {}
        for order, (idx, _inst) in enumerate(sorted_instances):
            ids[idx] = f"F{base_index + order:03d}"
        return ids

    return resolve


def crop_with_pad(image: np.ndarray, bbox, pad_ratio: float = 0.08) -> np.ndarray | None:
    if image is None:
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
            crop = crop_with_pad(image, bbox, crop_pad) if bbox is not None else None
            if crop is None or crop.size == 0:
                continue
            fish_id, _score, _top = recognizer.predict(crop, topk=topk)
            assignments[idx] = normalize_reid_id(fish_id)
        return assignments

    return resolve


def render_source_measurement_reid_video(
    output: Path,
    fps: float = 12.0,
    hold_frames: int = 36,
    transition_frames: int = 12,
    limit: int | None = None,
    use_trained_reid: bool = False,
    reid_config: Path | None = None,
    reid_weights: Path | None = None,
    prototype_dir: Path | None = None,
    prototype_cache: Path | None = None,
    reid_device: str = "cuda",
) -> dict:
    if not output.is_absolute():
        output = (REPO / output).resolve()
    measurement_root = find_measurement_root()
    config, FishPipeline = load_measurement_pipeline(measurement_root)
    images = demo_image_paths(measurement_root, limit=limit)

    output.parent.mkdir(parents=True, exist_ok=True)
    preview = output.with_suffix(".preview.jpg")
    rendered: list[np.ndarray] = []
    measured_images = 0

    pipeline = FishPipeline(config)
    trained_resolver = None
    if use_trained_reid:
        sys.path.insert(0, str(REPO / "tools"))
        from measurement_reid_fusion import FishReIDRecognizer

        trained_resolver = make_trained_reid_resolver(
            FishReIDRecognizer(
                config_file=reid_config,
                weights=reid_weights,
                prototype_dir=prototype_dir,
                prototype_cache=prototype_cache,
                device=reid_device,
            )
        )
    for image_no, image_path in enumerate(images, start=1):
        rel_image = image_path.relative_to(measurement_root)
        config.intermediate.save_id = f"source_reid_demo_{image_path.stem}"
        pipeline.set_identity_resolver(trained_resolver if trained_resolver is not None else make_identity_resolver(image_no))
        result = pipeline.run(str(rel_image))
        if result.plot is None or result.plot.fully_overlayed_image is None:
            continue

        rendered.append(result.plot.fully_overlayed_image.copy())
        measured_images += 1

    if not rendered:
        raise RuntimeError("No source measurement frames were rendered.")

    h, w = rendered[0].shape[:2]
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {output}")

    rendered_frames = 0
    try:
        cv2.imwrite(str(preview), rendered[0])
        for idx, frame in enumerate(rendered):
            for _ in range(max(1, hold_frames)):
                writer.write(frame)
                rendered_frames += 1

            if idx + 1 >= len(rendered):
                continue
            next_frame = rendered[idx + 1]
            steps = max(0, transition_frames)
            for t in range(1, steps + 1):
                alpha = t / float(steps + 1)
                blended = cv2.addWeighted(frame, 1.0 - alpha, next_frame, alpha, 0)
                writer.write(blended)
                rendered_frames += 1
    finally:
        writer.release()

    return {
        "output": str(output),
        "preview": str(preview),
        "measurement_root": str(measurement_root),
        "measured_images": measured_images,
        "frames": rendered_frames,
        "fps": fps,
        "hold_frames": hold_frames,
        "transition_frames": transition_frames,
        "duration_sec": round(rendered_frames / fps, 2) if fps else 0.0,
        "id_source": "trained_cadl_clipreid" if use_trained_reid else "demo_order_resolver",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "source_measurement_reid_demo" / "measurement_reid_source_rendered.mp4",
    )
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--hold-frames", type=int, default=36)
    parser.add_argument("--transition-frames", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--use-trained-reid", action="store_true")
    parser.add_argument("--reid-config", type=Path, default=REPO / "logs" / "measurement_coco_seaformer_pseudo_cadl_clipreid" / "config.yaml")
    parser.add_argument("--reid-weights", type=Path, default=REPO / "logs" / "measurement_coco_seaformer_pseudo_cadl_clipreid" / "model_best.pth")
    parser.add_argument("--prototype-dir", type=Path, default=REPO / "datasets" / "measurement_coco_seaformer_pseudo_reid" / "bounding_box_train")
    parser.add_argument("--prototype-cache", type=Path, default=ROOT / "outputs" / "source_measurement_reid_demo" / "trained_reid_prototype_cache.npz")
    parser.add_argument("--reid-device", default="cuda")
    args = parser.parse_args()

    summary = render_source_measurement_reid_video(
        output=args.output,
        fps=args.fps,
        hold_frames=args.hold_frames,
        transition_frames=args.transition_frames,
        limit=args.limit,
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

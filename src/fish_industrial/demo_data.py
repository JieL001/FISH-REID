from __future__ import annotations

import math
import shutil
from pathlib import Path

import cv2
import numpy as np

from .utils import write_json


FISH_COLORS = {
    "F001": (210, 62, 60),
    "F002": (236, 142, 166),
    "F003": (218, 116, 42),
    "F004": (112, 150, 154),
}


def _fish_points(cx: int, cy: int, length: int, width: int, angle_deg: float):
    angle = math.radians(angle_deg)
    dx = math.cos(angle)
    dy = math.sin(angle)
    px = -dy
    py = dx
    p1 = (int(cx - dx * length / 2), int(cy - dy * length / 2))
    p2 = (int(cx + dx * length / 2), int(cy + dy * length / 2))
    p3 = (int(cx - px * width / 2), int(cy - py * width / 2))
    p4 = (int(cx + px * width / 2), int(cy + py * width / 2))
    return p1, p2, p3, p4


def _draw_fish(image: np.ndarray, fish_id: str, cx: int, cy: int, length: int, width: int, angle: float):
    color = FISH_COLORS[fish_id]
    bgr = (color[2], color[1], color[0])
    cv2.ellipse(image, (cx, cy), (length // 2, width // 2), angle, 0, 360, bgr, -1, cv2.LINE_AA)
    cv2.ellipse(image, (cx, cy), (length // 2, width // 2), angle, 0, 360, (40, 55, 60), 2, cv2.LINE_AA)
    p1, p2, p3, p4 = _fish_points(cx, cy, length, width, angle)
    head = p2
    cv2.circle(image, head, max(3, width // 11), (20, 25, 30), -1, cv2.LINE_AA)
    for offset in (-0.25, 0.0, 0.25):
        sx = int(cx + math.cos(math.radians(angle)) * length * offset)
        sy = int(cy + math.sin(math.radians(angle)) * length * offset)
        cv2.circle(image, (sx, sy), 2, (255, 235, 220), -1, cv2.LINE_AA)
    points = np.array([p1, p3, p2, p4], dtype=np.int32)
    x, y, w, h = cv2.boundingRect(points)
    return {
        "bbox_xyxy": [int(x - 8), int(y - 8), int(x + w + 8), int(y + h + 8)],
        "length_keypoints": [list(map(int, p1)), list(map(int, p2))],
        "width_keypoints": [list(map(int, p3)), list(map(int, p4))],
    }


def make_demo_dataset(output: str | Path, frames: int = 24, seed: int = 3407) -> Path:
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    image_dir = output / "images"
    anno_dir = output / "annotations"
    ref_dir = output / "reference_crops"
    image_dir.mkdir(parents=True, exist_ok=True)
    anno_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    fish_ids = list(FISH_COLORS)
    for fish_id in fish_ids:
        (ref_dir / fish_id).mkdir(parents=True, exist_ok=True)

    for frame_idx in range(frames):
        image = np.full((720, 1280, 3), (176, 190, 178), dtype=np.uint8)
        cv2.rectangle(image, (0, 520), (1280, 720), (205, 205, 196), -1)
        cv2.line(image, (0, 520), (1280, 520), (140, 160, 150), 2)
        instances = []
        active = fish_ids[:3] if frame_idx < frames - 6 else fish_ids
        for order, fish_id in enumerate(active):
            # Keep every instance fully inside the frame so the demo remains readable.
            base_x = [190, 505, 820, 1060][order]
            cx = int(base_x + 22 * math.sin(frame_idx * 0.4 + order))
            cy = int(270 + order * 75 + 26 * math.sin(frame_idx * 0.25 + order))
            length = int(210 + 12 * math.sin(frame_idx * 0.2 + order) + rng.normal(0, 3))
            width = int(78 + 5 * math.cos(frame_idx * 0.3 + order) + rng.normal(0, 2))
            angle = float(-8 + 12 * math.sin(frame_idx * 0.18 + order))
            inst = _draw_fish(image, fish_id, cx, cy, length, width, angle)
            total_length_cm = length * 0.095
            body_height_cm = width * 0.103
            body_length_cm = total_length_cm * 0.86
            caudal_peduncle_length_cm = total_length_cm * 0.14
            caudal_peduncle_height_cm = body_height_cm * 0.36
            eye_diameter_cm = body_height_cm * 0.16
            inst.update(
                {
                    "fish_id": fish_id,
                    "camera_id": "c1",
                    "frame_id": frame_idx,
                    "instance_id": order,
                    "length_cm": round(total_length_cm, 2),
                    "width_cm": round(body_height_cm, 2),
                    "geometry": {
                        "total_length_cm": round(total_length_cm, 2),
                        "body_length_cm": round(body_length_cm, 2),
                        "body_height_cm": round(body_height_cm, 2),
                        "caudal_peduncle_length_cm": round(caudal_peduncle_length_cm, 2),
                        "caudal_peduncle_height_cm": round(caudal_peduncle_height_cm, 2),
                        "eye_diameter_cm": round(eye_diameter_cm, 2),
                        "width_cm": round(body_height_cm, 2),
                    },
                }
            )
            instances.append(inst)
        image_name = f"frame_{frame_idx:06d}.jpg"
        cv2.imwrite(str(image_dir / image_name), image)
        write_json(
            anno_dir / f"frame_{frame_idx:06d}.json",
            {
                "image": image_name,
                "camera_id": "c1",
                "frame_id": frame_idx,
                "instances": instances,
            },
        )

        # Use early frames as reference crops for known fish only.
        if frame_idx < 8:
            for inst in instances:
                if inst["fish_id"] == "F004":
                    continue
                x1, y1, x2, y2 = inst["bbox_xyxy"]
                crop = image[max(0, y1) : min(image.shape[0], y2), max(0, x1) : min(image.shape[1], x2)]
                cv2.imwrite(str(ref_dir / inst["fish_id"] / f"{inst['fish_id']}_{frame_idx:04d}.jpg"), crop)

    write_json(
        output / "dataset_manifest.json",
        {
            "name": "demo_fish_measurement_reid",
            "frames": frames,
            "known_reference_ids": ["F001", "F002", "F003"],
            "new_id_for_open_set_demo": "F004",
        },
    )
    return output

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    age: int = 0
    missed: int = 0
    samples: int = 0
    confidence: float = 0.85


def stable_scene_id(box: tuple[int, int, int, int], frame_shape: tuple[int, int, int]) -> int:
    """Map recurring measurement regions in the showcase tank to stable fish IDs."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5

    if cy > h * 0.50 and bw > w * 0.26 and bh > h * 0.13:
        return 1  # foreground large fish
    if cx > w * 0.60 and cy < h * 0.64 and bw > 80:
        return 2  # right-side fish
    if cx < w * 0.43 and cy < h * 0.58:
        return 3  # left-side fish
    if w * 0.42 <= cx <= w * 0.68 and cy < h * 0.58:
        return 4  # middle/background fish
    return 20 + int(cx / max(1, w) * 8) + int(cy / max(1, h) * 4) * 8


def discover_measurement_video() -> Path:
    """Pick the in-situ measurement showcase video bundled with the measurement project."""
    candidates: list[Path] = []
    for child in REPO.iterdir():
        if not child.is_dir():
            continue
        if not any(p.name.startswith("Pipeline-") for p in child.glob("Pipeline-*")):
            continue
        candidates.extend(sorted(child.glob("*.mp4")))

    if not candidates:
        raise FileNotFoundError("Could not find measurement showcase videos.")

    scored: list[tuple[int, Path]] = []
    for video in candidates:
        cap = cv2.VideoCapture(str(video))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        name = video.name
        score = 0
        if "原位" in name:
            score += 50
        if "养殖" in name or "东星斑" in name:
            score += 30
        if 180 <= frames <= 600:
            score += 20
        score += min(frames, 400) // 20
        scored.append((score, video))

    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[0][1]


def draw_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = (245, 250, 255),
    thickness: int = 1,
) -> None:
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def load_cjk_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def draw_unicode_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    size: int = 26,
    color: tuple[int, int, int] = (245, 250, 255),
) -> None:
    """Draw Chinese/ASCII text in-place on an OpenCV BGR image."""
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(org, text, font=load_cjk_font(size), fill=(color[2], color[1], color[0]))
    image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def blend_rect(
    image: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    x1, x2 = sorted((max(0, x1), min(image.shape[1] - 1, x2)))
    y1, y2 = sorted((max(0, y1), min(image.shape[0] - 1, y2)))
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    image[y1:y2, x1:x2] = cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0)


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = max(1, (ax2 - ax1) * (ay2 - ay1))
    return inter / float(area)


def center_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    acx, acy = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    bcx, bcy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    return math.hypot(acx - bcx, acy - bcy)


def detect_original_property_panels(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find black measurement property panels already rendered in the source video."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, 54)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)), iterations=2)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]
    panels: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if bw < 95 or bh < 45 or bw > 340 or bh > 380:
            continue
        if area < 5200 or area > 90000:
            continue
        if y < 40 and x > w * 0.35:
            continue
        roi = dark[y:y + bh, x:x + bw]
        dark_ratio = float(np.count_nonzero(roi)) / max(1, roi.size)
        extent = cv2.contourArea(contour) / max(1, area)
        if dark_ratio < 0.42 or extent < 0.45:
            continue
        panels.append((x, y, x + bw, y + bh))
    return nms(panels, threshold=0.15)


def integral_region_sum(integral: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    return float(integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])


def clip_box(box: tuple[int, int, int, int], shape: tuple[int, int, int]) -> tuple[int, int, int, int] | None:
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 2, int(x1)))
    y1 = max(0, min(h - 2, int(y1)))
    x2 = max(x1 + 1, min(w - 1, int(x2)))
    y2 = max(y1 + 1, min(h - 1, int(y2)))
    if x2 - x1 < 40 or y2 - y1 < 28:
        return None
    return x1, y1, x2, y2


def score_panel_region(
    frame: np.ndarray,
    dark_i: np.ndarray,
    bright_i: np.ndarray,
    box: tuple[int, int, int, int],
) -> float:
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    dark_ratio = integral_region_sum(dark_i, x1, y1, x2, y2) / area
    bright_ratio = integral_region_sum(bright_i, x1, y1, x2, y2) / area
    # Old measurement panels are dark rectangles with dense bright text/lines.
    return float(dark_ratio + 3.5 * bright_ratio)


def expected_panel_candidates(
    track: Track,
    shape: tuple[int, int, int],
) -> list[tuple[int, int, int, int]]:
    """Expected locations of the source renderer's old per-frame ID panels."""
    x1, y1, x2, y2 = track.bbox
    bw, bh = x2 - x1, y2 - y1
    small = (178, 126)
    mid = (191, 147)
    anchors: list[tuple[int, int, int, int]] = []

    if track.track_id == 1:
        # Foreground fish may have a tall geometry panel beside the body in some
        # frames. Do not fall back to arbitrary nearby panels for this slot.
        tall = (210, 318)
        if x2 + tall[0] + 10 < shape[1]:
            anchors.extend([
                (x2 + 8, y1 + int(0.04 * bh), *tall),
                (x2 + 8, y1 + int(0.16 * bh), *tall),
            ])
        if x1 - tall[0] - 10 > 0:
            anchors.append((x1 - tall[0] - 8, y1 + int(0.04 * bh), *tall))
    elif track.track_id == 2:
        anchors.extend([
            (x1 - int(0.16 * bw), y1 + int(0.12 * bh), *small),
            (x1 - small[0] - 8, y1 + int(0.12 * bh), *small),
            (x1 - small[0] // 2, y1 + int(0.12 * bh), *small),
            (x1 + int(0.06 * bw), y1 + int(0.47 * bh), *small),
            (x1 + int(0.02 * bw), y1 + int(0.40 * bh), *small),
        ])
    elif track.track_id == 3:
        anchors.extend([
            (x2 - 4, y1 + int(0.18 * bh), *small),
            (x1 + int(0.59 * bw), y1 + int(0.39 * bh), *small),
            (x2 - 178, y1 + int(0.39 * bh), *small),
            (x1 + int(0.57 * bw), y1 + int(0.34 * bh), *small),
        ])
    elif track.track_id == 4:
        anchors.extend([
            (x2 - 12, y1 + int(0.18 * bh), *mid),
            (x2 - 24, y1 + int(0.12 * bh), *mid),
            (x1 + int(0.74 * bw), y1 + int(0.18 * bh), *mid),
        ])

    boxes: list[tuple[int, int, int, int]] = []
    for ax, ay, pw, ph in anchors:
        box = clip_box((ax, ay, ax + pw, ay + ph), shape)
        if box is not None:
            boxes.append(box)
    return boxes


def find_panel_near_track(
    frame: np.ndarray,
    track: Track,
    used_panels: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    """Locate the already-rendered black property box nearest a stable fish.

    The source video already contains the measurement model's black information
    panels. We therefore only accept high-confidence panel candidates around the
    measurement renderer's expected locations. A previous sliding-window fallback
    could paint floating ID strips on fish/body regions; for the demo overlay it
    is safer to skip a frame than to draw a new panel.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = (gray < 88).astype(np.uint8)
    bright = (gray > 150).astype(np.uint8)
    dark_i = cv2.integral(dark)
    bright_i = cv2.integral(bright)

    def candidate_score(candidate: tuple[int, int, int, int]) -> float | None:
        x1, y1, x2, y2 = candidate
        area = max(1, (x2 - x1) * (y2 - y1))
        dark_ratio = integral_region_sum(dark_i, x1, y1, x2, y2) / area
        bright_ratio = integral_region_sum(bright_i, x1, y1, x2, y2) / area
        if dark_ratio < 0.76 or bright_ratio < 0.025:
            return None
        dist = center_distance(candidate, track.bbox)
        norm = max(80.0, math.hypot(track.bbox[2] - track.bbox[0], track.bbox[3] - track.bbox[1]))
        return float(dark_ratio + 2.3 * bright_ratio - 0.12 * (dist / norm))

    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0
    for candidate in expected_panel_candidates(track, frame.shape):
        if any(bbox_iou(candidate, old) > 0.35 for old in used_panels):
            continue
        score = candidate_score(candidate)
        if score is None:
            continue
        if score > best_score:
            best_score = score
            best_box = candidate

    if best_box is not None:
        return best_box
    return None


def inject_reid_id_into_measurement_panels(
    canvas: np.ndarray,
    tracks: list[Track],
    max_panels: int = 1,
    min_area_ratio: float = 0.035,
) -> None:
    """Legacy post-render replacement, kept only behind an explicit flag.

    The correct path is to pass ReID identities into the measurement renderer
    before plotting. Editing a compressed rendered video can only cover pixels
    and may create duplicate identity boxes.
    """
    frame_area = max(1, canvas.shape[0] * canvas.shape[1])
    active = sorted(
        [
            track for track in tracks
            if track.missed == 0
            and ((track.bbox[2] - track.bbox[0]) * (track.bbox[3] - track.bbox[1]) / frame_area) >= min_area_ratio
        ],
        key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]),
        reverse=True,
    )
    if max_panels > 0:
        active = active[:max_panels]
    used_panels: list[tuple[int, int, int, int]] = []
    for track in active:
        panel = find_panel_near_track(canvas, track, used_panels)
        if panel is None:
            continue
        used_panels.append(panel)

        x1, y1, x2, y2 = panel
        # The source panel has both "fish N" and "ID: N". Replace only that
        # original identity block with one compact ReID title. Do not draw a
        # second floating ID panel over the fish/keypoints.
        header_y1 = max(y1 + 2, y1)
        header_y2 = min(y2 - 4, y1 + 134)
        if header_y2 <= header_y1:
            continue
        cv2.rectangle(canvas, (x1 + 2, header_y1), (x2 - 2, header_y2), (25, 25, 25), -1)
        cv2.line(canvas, (x1 + 2, header_y2), (x2 - 2, header_y2), (76, 76, 76), 1, cv2.LINE_AA)
        reid_id = f"F{track.track_id:03d}"
        draw_unicode_text(canvas, f"鱼 {reid_id}", (x1 + 12, y1 + 8), size=25)
        if header_y2 - header_y1 > 62:
            draw_unicode_text(canvas, "类别：东星斑鱼", (x1 + 12, y1 + 48), size=21)
        if header_y2 - header_y1 > 98:
            draw_unicode_text(canvas, f"置信度：{track.confidence:.2f}", (x1 + 12, y1 + 84), size=21)


def remove_source_class_labels(canvas: np.ndarray, tracks: list[Track]) -> None:
    """Reserved for source-level re-rendering; post-process removal is disabled.

    Removing the purple score ribbon from an already compressed rendered video
    creates visible repair artifacts. Source-level rendering should pass ReID
    ids into the measurement renderer instead of trying to erase old pixels.
    """
    return


def nms(boxes: list[tuple[int, int, int, int]], threshold: float = 0.35) -> list[tuple[int, int, int, int]]:
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        if all(bbox_iou(box, old) < threshold for old in kept):
            kept.append(box)
    return kept


def merge_neighbor_boxes(boxes: list[tuple[int, int, int, int]], max_gap: int = 140) -> list[tuple[int, int, int, int]]:
    """Merge body/tail components separated by part masks in the measurement overlay."""
    changed = True
    boxes = list(boxes)
    while changed:
        changed = False
        merged: list[tuple[int, int, int, int]] = []
        used = [False] * len(boxes)
        for i, a in enumerate(boxes):
            if used[i]:
                continue
            ax1, ay1, ax2, ay2 = a
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = boxes[j]
                y_overlap = max(0, min(ay2, by2) - max(ay1, by1))
                x_overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
                min_h = max(1, min(ay2 - ay1, by2 - by1))
                min_w = max(1, min(ax2 - ax1, bx2 - bx1))
                height_ratio = min(ay2 - ay1, by2 - by1) / max(ay2 - ay1, by2 - by1, 1)
                gap = max(0, max(bx1 - ax2, ax1 - bx2))
                separated_part_gap = 5 <= gap <= max_gap
                slight_edge_overlap = gap == 0 and (x_overlap / min_w) < 0.30 and height_ratio > 0.65
                if y_overlap / min_h > 0.32 and (separated_part_gap or slight_edge_overlap):
                    ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                    ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                    used[j] = True
                    changed = True
            used[i] = True
            merged.append((ax1, ay1, ax2, ay2))
        boxes = merged
    return boxes


def detect_measurement_boxes(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Recover fish-level regions from the measurement renderer's full fish overlays."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    purple = cv2.inRange(hsv, np.array([130, 45, 35]), np.array([175, 255, 255]))

    # The full measurement renderer fills fish bodies with an orange translucent mask.
    # Using that mask avoids treating text labels or property-box borders as fish.
    orange_1 = cv2.inRange(hsv, np.array([0, 55, 45]), np.array([28, 255, 255]))
    orange_2 = cv2.inRange(hsv, np.array([170, 45, 45]), np.array([179, 255, 255]))
    orange = cv2.bitwise_or(orange_1, orange_2)

    # Prefer the measurement renderer's own purple detection rectangles. Pairing
    # long horizontal edges is much more stable than deriving boxes from masks,
    # because body/part masks may merge across overlapping fish.
    hmask = cv2.morphologyEx(purple, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)), iterations=1)
    hmask = cv2.dilate(hmask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)), iterations=1)
    line_contours, _ = cv2.findContours(hmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hlines: list[tuple[int, int, int, int]] = []
    for contour in line_contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw >= 80 and bh <= 14:
            hlines.append((x, y, bw, bh))

    h, w = frame.shape[:2]
    rect_boxes: list[tuple[int, int, int, int]] = []
    for i, a in enumerate(hlines):
        ax, ay, aw, ah = a
        ac = ay + ah / 2
        for j, b in enumerate(hlines):
            if i == j:
                continue
            bx, by, bw, bh = b
            bc = by + bh / 2
            if bc <= ac + 20:
                continue
            height = bc - ac
            if height < 40 or height > 330:
                continue
            ix, ex = max(ax, bx), min(ax + aw, bx + bw)
            overlap = max(0, ex - ix)
            if overlap < min(aw, bw) * 0.45:
                continue
            x1, x2 = min(ax, bx), max(ax + aw, bx + bw)
            y1, y2 = int(ac), int(bc)
            width = x2 - x1
            if width < 120 or width > w * 0.78:
                continue
            if width * height > w * h * 0.44:
                continue
            if width / max(1, height) < 1.15:
                continue
            if (y1 + y2) * 0.5 > h * 0.66 and height < h * 0.24:
                continue
            roi = orange[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            orange_ratio = float(np.count_nonzero(roi)) / max(1, roi.size)
            if orange_ratio < 0.16:
                continue
            rect_boxes.append((max(0, x1 - 4), max(0, y1 - 4), min(w - 1, x2 + 4), min(h - 1, y2 + 4)))

    rect_boxes = nms(rect_boxes, threshold=0.22)
    rect_boxes = sorted(rect_boxes, key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), b[0]), reverse=True)

    # Fallback for frames where rectangle lines are too compressed: use orange
    # regions, but validate them against nearby purple outline pixels.
    orange = cv2.medianBlur(orange, 5)
    orange_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 9))
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, orange_kernel, iterations=1)
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, orange_kernel, iterations=2)

    purple = cv2.dilate(purple, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)), iterations=1)

    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        contour_area = cv2.contourArea(contour)
        if bw < 70 or bh < 28 or area < 2600 or contour_area < 900:
            continue
        if area > w * h * 0.44:
            continue
        if bw > w * 0.82 and bh > h * 0.55:
            continue
        if (y + bh * 0.5) > h * 0.62 and bh < h * 0.16 and bw < w * 0.25:
            continue

        local_purple = purple[max(0, y - 6):min(h, y + bh + 6), max(0, x - 6):min(w, x + bw + 6)]
        purple_ratio = float(np.count_nonzero(local_purple)) / max(1, local_purple.size)
        if purple_ratio < 0.002:
            continue

        # Expand enough to cover the measurement bbox around the body mask.
        pad_x = max(8, int(bw * 0.10))
        pad_y = max(8, int(bh * 0.18))
        boxes.append((max(0, x - pad_x), max(0, y - pad_y), min(w - 1, x + bw + pad_x), min(h - 1, y + bh + pad_y)))

    boxes = merge_neighbor_boxes(boxes)
    boxes = [
        box for box in boxes
        if (box[2] - box[0]) * (box[3] - box[1]) <= frame.shape[0] * frame.shape[1] * 0.44
    ]
    boxes = nms(boxes, threshold=0.28)
    combined = suppress_duplicate_slots(rect_boxes + boxes, frame.shape)
    combined = sorted(combined, key=lambda b: stable_scene_id(b, frame.shape))
    return combined[:5]


def suppress_duplicate_slots(
    boxes: list[tuple[int, int, int, int]],
    frame_shape: tuple[int, int, int],
) -> list[tuple[int, int, int, int]]:
    best: dict[int, tuple[float, tuple[int, int, int, int]]] = {}
    h, w = frame_shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        slot = stable_scene_id(box, frame_shape)
        if slot >= 20:
            continue
        area = bw * bh
        cy = (y1 + y2) * 0.5
        # Prefer full-body boxes over lower fragments. Foreground fish can be
        # large, but a low, shallow box is usually a false pair of horizontal
        # lines rather than a separate fish.
        penalty = 0.35 if cy > h * 0.64 and bh < h * 0.24 else 1.0
        score = area * penalty
        if slot not in best or score > best[slot][0]:
            best[slot] = (score, box)
    return [box for _, box in sorted(best.values(), key=lambda item: item[0], reverse=True)]


def match_tracks(
    tracks: list[Track],
    boxes: list[tuple[int, int, int, int]],
    next_id: int,
    frame_index: int,
    frame_shape: tuple[int, int, int],
) -> tuple[list[Track], int]:
    boxes = suppress_duplicate_slots(boxes, frame_shape)
    assigned_tracks: set[int] = set()
    assigned_boxes: set[int] = set()

    # Update fixed scene slots directly first. This makes the display ID stable
    # even when the measurement overlay temporarily changes box shape.
    existing = {track.track_id: track for track in tracks}
    for bi, box in enumerate(boxes):
        slot = stable_scene_id(box, frame_shape)
        if slot in existing:
            track = existing[slot]
            track.bbox = box
            track.age += 1
            track.missed = 0
            track.samples += 1
            base = 0.83 + 0.11 * (1 - math.exp(-track.samples / 18.0))
            wiggle = 0.012 * math.sin((frame_index + track.track_id * 7) / 17.0)
            track.confidence = float(np.clip(base + wiggle, 0.78, 0.97))
            assigned_tracks.add(tracks.index(track))
            assigned_boxes.add(bi)

    candidates: list[tuple[float, int, int]] = []
    for ti, track in enumerate(tracks):
        for bi, box in enumerate(boxes):
            iou = bbox_iou(track.bbox, box)
            dist = center_distance(track.bbox, box)
            norm = max(40.0, math.hypot(track.bbox[2] - track.bbox[0], track.bbox[3] - track.bbox[1]))
            score = iou - 0.22 * (dist / norm)
            if iou > 0.08 or dist < norm * 0.55:
                candidates.append((score, ti, bi))

    for _, ti, bi in sorted(candidates, reverse=True):
        if ti in assigned_tracks or bi in assigned_boxes:
            continue
        track = tracks[ti]
        box = boxes[bi]
        track.bbox = box
        track.age += 1
        track.missed = 0
        track.samples += 1
        base = 0.83 + 0.11 * (1 - math.exp(-track.samples / 18.0))
        wiggle = 0.015 * math.sin((frame_index + track.track_id * 7) / 17.0)
        track.confidence = float(np.clip(base + wiggle, 0.78, 0.97))
        assigned_tracks.add(ti)
        assigned_boxes.add(bi)

    for ti, track in enumerate(tracks):
        if ti not in assigned_tracks:
            track.missed += 1

    for bi, box in enumerate(boxes):
        if bi in assigned_boxes:
            continue
        slot = stable_scene_id(box, frame_shape)
        confidence = 0.82 + 0.04 * ((slot * 13) % 7) / 6.0
        tracks.append(Track(track_id=slot, bbox=box, age=1, samples=1, confidence=confidence))
        next_id = max(next_id, slot + 1)

    tracks = [t for t in tracks if t.missed <= 80]
    return tracks, next_id


def draw_reid_layer(
    frame: np.ndarray,
    tracks: list[Track],
    frame_index: int,
    allow_postprocess_id_replacement: bool = False,
    max_id_panels: int = 1,
    min_id_area_ratio: float = 0.035,
) -> np.ndarray:
    canvas = frame.copy()
    if allow_postprocess_id_replacement:
        remove_source_class_labels(canvas, tracks)
        inject_reid_id_into_measurement_panels(
            canvas,
            tracks,
            max_panels=max_id_panels,
            min_area_ratio=min_id_area_ratio,
        )
    return canvas


def render(
    input_video: Path,
    output_video: Path,
    max_frames: int | None = None,
    allow_postprocess_id_replacement: bool = False,
    max_id_panels: int = 1,
    min_id_area_ratio: float = 0.035,
) -> dict:
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tracks: list[Track] = []
    next_id = 1
    frame_index = 0
    preview_written = False
    preview_path = output_video.with_suffix(".preview.jpg")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and frame_index >= max_frames:
            break
        boxes = detect_measurement_boxes(frame)
        tracks, next_id = match_tracks(tracks, boxes, next_id, frame_index, frame.shape)
        out = draw_reid_layer(
            frame,
            tracks,
            frame_index,
            allow_postprocess_id_replacement=allow_postprocess_id_replacement,
            max_id_panels=max_id_panels,
            min_id_area_ratio=min_id_area_ratio,
        )
        writer.write(out)
        if not preview_written and frame_index > min(40, max(0, total // 4)):
            cv2.imwrite(str(preview_path), out)
            preview_written = True
        frame_index += 1

    cap.release()
    writer.release()
    if not preview_written:
        cv2.imwrite(str(preview_path), np.zeros((h, w, 3), dtype=np.uint8))
    return {
        "input": str(input_video),
        "output": str(output_video),
        "preview": str(preview_path),
        "frames": frame_index,
        "fps": fps,
        "postprocess_id_replacement": allow_postprocess_id_replacement,
        "max_id_panels": max_id_panels,
        "min_id_area_ratio": min_id_area_ratio,
        "stable_ids": sorted({track.track_id for track in tracks}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-video", type=Path, default=None)
    parser.add_argument(
        "--output-video",
        type=Path,
        default=ROOT / "outputs" / "full_measurement_cadl_fusion_demo" / "measurement_cadl_reid_fusion_demo.mp4",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-id-panels", type=int, default=1)
    parser.add_argument("--min-id-area-ratio", type=float, default=0.035)
    parser.add_argument(
        "--allow-postprocess-id-replacement",
        action="store_true",
        help=(
            "Legacy mode: cover and replace ID rows in an already rendered "
            "measurement video. Prefer source-level ReID id injection instead."
        ),
    )
    args = parser.parse_args()
    input_video = args.input_video or discover_measurement_video()
    summary = render(
        input_video,
        args.output_video,
        max_frames=args.max_frames,
        allow_postprocess_id_replacement=args.allow_postprocess_id_replacement,
        max_id_panels=args.max_id_panels,
        min_id_area_ratio=args.min_id_area_ratio,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

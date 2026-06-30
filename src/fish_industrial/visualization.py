from __future__ import annotations

import cv2
import numpy as np


def draw_results(image, results: list[dict]):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for item in results:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        known = item["predicted_id"] != "UNKNOWN"
        color = (42, 182, 149) if known else (36, 120, 245)
        warn = (26, 88, 210)
        panel = (18, 24, 31)

        # A mask-like body overlay makes annotation frames feel closer to the
        # detector/segmenter output even when the demo source only has boxes.
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        axes = (max(10, int((x2 - x1) * 0.46)), max(8, int((y2 - y1) * 0.43)))
        body_layer = canvas.copy()
        cv2.ellipse(body_layer, (cx, cy), axes, 0, 0, 360, color, -1)
        canvas = cv2.addWeighted(body_layer, 0.26, canvas, 0.74, 0)
        cv2.ellipse(canvas, (cx, cy), axes, 0, 0, 360, color, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        length_pts = item.get("length_keypoints") or []
        width_pts = item.get("width_keypoints") or []
        if len(length_pts) == 2:
            p1 = tuple(int(round(v)) for v in length_pts[0])
            p2 = tuple(int(round(v)) for v in length_pts[1])
            cv2.line(canvas, p1, p2, warn, 3, cv2.LINE_AA)
            for idx, p in enumerate((p1, p2)):
                cv2.circle(canvas, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, p, 5, warn, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"L{idx+1}", (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if len(width_pts) == 2:
            p1 = tuple(int(round(v)) for v in width_pts[0])
            p2 = tuple(int(round(v)) for v in width_pts[1])
            cv2.line(canvas, p1, p2, (40, 220, 80), 3, cv2.LINE_AA)
            for idx, p in enumerate((p1, p2)):
                cv2.circle(canvas, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, p, 5, (40, 220, 80), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"W{idx+1}", (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        label = f"{item['predicted_id']}  {item['score']:.2f}"
        tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0]
        lx = min(max(0, x1), max(0, width - tw - 16))
        ly = max(26, y1 - 8)
        cv2.rectangle(canvas, (lx, ly - th - 11), (lx + tw + 14, ly + 6), color, -1)
        cv2.putText(canvas, label, (lx + 7, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

        geom = item.get("geometry") or {}
        lines = [
            f"ID: {item['predicted_id']}",
            f"conf: {item['score']:.2f}",
            f"length: {item['length_cm']:.1f} cm",
            f"width: {item['width_cm']:.1f} cm",
            f"body: {geom.get('body_length_cm', item['length_cm']):.1f} cm",
            f"tail: {geom.get('caudal_peduncle_length_cm', 0.0):.1f} cm",
            f"eye: {geom.get('eye_diameter_cm', 0.0):.1f} cm",
            "status: enrolled" if known else "status: to-enroll",
        ]
        panel_w = 210
        panel_h = 24 + 21 * len(lines)
        px = min(width - panel_w - 8, max(8, x2 + 10))
        if px < x2:
            px = max(8, x1 - panel_w - 10)
        py = min(max(8, y1), height - panel_h - 8)
        cv2.rectangle(canvas, (px, py), (px + panel_w, py + panel_h), panel, -1)
        cv2.rectangle(canvas, (px, py), (px + panel_w, py + panel_h), color, 1)
        for i, text in enumerate(lines):
            cv2.putText(canvas, text, (px + 10, py + 24 + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 241, 245), 1, cv2.LINE_AA)

    title = "Fish measurement + CADL ReID + enrollment demo"
    tw, th = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0]
    cv2.rectangle(canvas, (10, 10), (min(width - 10, 34 + tw), 58), (18, 24, 31), -1)
    cv2.putText(canvas, title, (24, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 248, 255), 2, cv2.LINE_AA)
    return canvas

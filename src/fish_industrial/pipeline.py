from __future__ import annotations

from pathlib import Path

import cv2

from .continual import EnrollmentManager
from .backends.reid_backend import PrototypeGalleryBackend, ReIDBackend
from .measurement import AnnotationMeasurementBackend
from .backends.measurement_backend import MeasurementBackend
from .utils import crop_xyxy, list_images, write_json
from .visualization import draw_results


class JointPipeline:
    def __init__(
        self,
        dataset_dir: str | Path,
        gallery_path: str | Path | None,
        output_dir: str | Path,
        topk: int = 5,
        mm_per_pixel: float = 0.72,
        length_mm_per_pixel: float | None = None,
        width_mm_per_pixel: float | None = None,
        use_annotation_measurements: bool = True,
        collect_unknown: bool = True,
        measurement_backend: MeasurementBackend | None = None,
        reid_backend: ReIDBackend | None = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir = self.dataset_dir / "images"
        self.crop_dir = self.output_dir / "crops"
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir = self.output_dir / "results"
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.vis_dir = self.output_dir / "visualizations"
        self.vis_dir.mkdir(parents=True, exist_ok=True)
        self.measurement = measurement_backend or AnnotationMeasurementBackend(
            self.dataset_dir / "annotations",
            mm_per_pixel=mm_per_pixel,
            length_mm_per_pixel=length_mm_per_pixel,
            width_mm_per_pixel=width_mm_per_pixel,
            use_annotation_measurements=use_annotation_measurements,
        )
        if reid_backend is not None:
            self.gallery = reid_backend
        else:
            if gallery_path is None:
                raise ValueError("gallery_path is required when reid_backend is not provided.")
            self.gallery = PrototypeGalleryBackend.load(gallery_path)
        self.enrollment = EnrollmentManager(self.output_dir)
        self.topk = topk
        self.collect_unknown = collect_unknown

    def run(self) -> dict:
        image_paths = list_images(self.image_dir)
        all_results = []
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            measured = self.measurement.detect_and_measure(image_path)
            frame_results = []
            for item in measured:
                crop = crop_xyxy(image, item.bbox_xyxy)
                crop_name = f"{image_path.stem}_{item.instance_id:02d}.jpg"
                crop_path = self.crop_dir / crop_name
                cv2.imwrite(str(crop_path), crop)
                pred, score, topk = self.gallery.query(crop, topk=self.topk)
                result = {
                    "image": image_path.name,
                    "frame_id": item.frame_id,
                    "instance_id": item.instance_id,
                    "camera_id": item.camera_id,
                    "bbox_xyxy": item.bbox_xyxy,
                    "length_cm": item.length_cm,
                    "width_cm": item.width_cm,
                    "length_keypoints": item.length_keypoints,
                    "width_keypoints": item.width_keypoints,
                    "geometry": item.geometry,
                    "predicted_id": pred,
                    "score": round(float(score), 4),
                    "topk": topk,
                    "crop": str(crop_path),
                }
                if item.source_fish_id is not None:
                    result["source_fish_id"] = item.source_fish_id
                if pred == "UNKNOWN" and self.collect_unknown:
                    self.enrollment.collect_unknown(crop_path, result)
                frame_results.append(result)
                all_results.append(result)
            write_json(self.result_dir / f"{image_path.stem}.json", {"image": image_path.name, "instances": frame_results})
            vis = draw_results(image, frame_results)
            cv2.imwrite(str(self.vis_dir / image_path.name), vis)
        summary = {
            "images": len(image_paths),
            "instances": len(all_results),
            "known": sum(1 for r in all_results if r["predicted_id"] != "UNKNOWN"),
            "unknown": sum(1 for r in all_results if r["predicted_id"] == "UNKNOWN"),
            "output_dir": str(self.output_dir),
        }
        write_json(self.output_dir / "summary.json", summary)
        return summary

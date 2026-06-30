from __future__ import annotations

import argparse
from pathlib import Path


README = """# Fish measurement + ReID dataset

Required structure:

```text
images/
annotations/
reference_crops/
  F001/
  F002/
```

Each image should have a matching JSON file under `annotations/`.
The JSON filename can be arbitrary, but one JSON should describe one image.

Minimum instance fields:

- `fish_id`: verified identity for training or reference images.
- `bbox_xyxy`: `[x1, y1, x2, y2]` in image pixels.
- `length_keypoints`: two points from head/tail or total-length endpoints.
- `width_keypoints`: two points across body width or body height.
- `geometry`: optional measured traits in centimeters.

Recommended geometry fields:

- `total_length_cm`
- `body_length_cm`
- `body_height_cm`
- `caudal_peduncle_length_cm`
- `caudal_peduncle_height_cm`
- `eye_diameter_cm`
- `width_cm`
"""


EXAMPLE_JSON = """{
  "image": "frame_000001.jpg",
  "camera_id": "c1",
  "frame_id": 1,
  "instances": [
    {
      "instance_id": 0,
      "fish_id": "F001",
      "bbox_xyxy": [120, 80, 460, 210],
      "length_keypoints": [[130, 145], [450, 145]],
      "width_keypoints": [[290, 100], [290, 195]],
      "geometry": {
        "total_length_cm": 20.1,
        "body_length_cm": 17.3,
        "body_height_cm": 8.2,
        "caudal_peduncle_length_cm": 2.8,
        "caudal_peduncle_height_cm": 3.0,
        "eye_diameter_cm": 1.3,
        "width_cm": 8.2
      }
    }
  ]
}
"""


def init_dataset_template(dataset: str | Path, overwrite_example: bool = False) -> dict:
    dataset = Path(dataset)
    paths = [
        dataset / "images",
        dataset / "annotations",
        dataset / "reference_crops" / "F001",
        dataset / "reference_crops" / "F002",
    ]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)

    readme_path = dataset / "README_DATASET.md"
    if overwrite_example or not readme_path.exists():
        readme_path.write_text(README, encoding="utf-8")

    example_path = dataset / "annotations" / "frame_000001.example.json"
    if overwrite_example or not example_path.exists():
        example_path.write_text(EXAMPLE_JSON, encoding="utf-8")

    return {
        "dataset": str(dataset),
        "created_dirs": [str(path) for path in paths],
        "readme": str(readme_path),
        "example_annotation": str(example_path),
        "next_step": f"python scripts/20_validate_dataset.py --dataset {dataset}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--overwrite-example", action="store_true")
    args = parser.parse_args()
    print(init_dataset_template(args.dataset, args.overwrite_example))


if __name__ == "__main__":
    main()

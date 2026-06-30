# Measurement-Identity Observation Schema

This file defines the standard table that connects fish measurement, ReID,
open-set enrollment, and continual learning.

## Purpose

The joint pipeline produces one observation per detected fish instance. Each
observation should contain:

- where the fish was seen: image, frame, camera, instance, crop, bounding box;
- who the fish is: ReID identity, score, known/unknown status, optional verified
  source identity;
- what was measured: total length, body length, body height, caudal-peduncle
  length, caudal-peduncle height, eye diameter, and width;
- whether the record is suitable for downstream use: geometry completeness and
  measurement-quality score.

The table is the correct hand-off point for:

- identity archive and individual growth records;
- unknown-fish review and new identity enrollment;
- old-identity sample collection for continual learning;
- dashboard, database, and farm-management integration.

## Export Command

Run inference first, then export the observation table:

```powershell
cd industrial_fish_measurement_reid
powershell -ExecutionPolicy Bypass -File scripts/infer_deploy.ps1 -Dataset data/your_dataset
python scripts/35_export_identity_observations.py --results outputs/deploy_inference/results --output outputs/identity_observations
python scripts/36_build_identity_profiles.py --observations outputs/identity_observations/identity_measurement_observations.csv --output outputs/identity_profiles
```

The exporter writes:

```text
outputs/identity_observations/
  identity_measurement_observations.csv
  identity_measurement_observations.jsonl
  identity_measurement_observations_summary.json
```

The profile builder writes:

```text
outputs/identity_profiles/
  identity_profiles.json
  unknown_enrollment_queue.csv
  manual_review_queue.csv
  continual_learning_candidates.csv
  identity_profile_summary.json
```

## Core Columns

| Column | Meaning |
|---|---|
| `observation_id` | Stable ID built from camera, frame, and instance. |
| `image`, `source_image` | Input image name/path. |
| `frame_id`, `camera_id`, `instance_id` | Frame-level detection identity before ReID. |
| `tracklet_id` | Optional tracklet ID if video tracking is available. |
| `reid_id` | Final identity from the ReID backend; can be `UNKNOWN`. |
| `reid_score` | ReID matching score. |
| `reid_status` | `known` or `unknown`. |
| `source_fish_id` | Verified annotation ID if available for training/evaluation. |
| `bbox_x1..bbox_y2` | Detection box. |
| `crop` | Saved crop path for audit, enrollment, or retraining. |
| `measurement_quality` | Fraction of expected geometry fields present. |
| `has_full_geometry` | Whether all expected measurement fields are present. |
| `topk_json` | ReID top-k candidates for review. |

## Geometry Columns

Each geometry field is exported in cm and mm:

| cm column | mm column | Meaning |
|---|---|---|
| `total_length_cm` | `total_length_mm` | Total fish length. |
| `body_length_cm` | `body_length_mm` | Body length excluding tail extension. |
| `body_height_cm` | `body_height_mm` | Body height. |
| `caudal_peduncle_length_cm` | `caudal_peduncle_length_mm` | Caudal-peduncle length. |
| `caudal_peduncle_height_cm` | `caudal_peduncle_height_mm` | Caudal-peduncle height. |
| `eye_diameter_cm` | `eye_diameter_mm` | Eye diameter. |
| `width_cm` | `width_mm` | Width field used by the engineering wrapper. |

## How It Connects to the Measurement Project

The underwater measurement project already supports ReID ID injection. The
correct integration path is:

1. The measurement pipeline detects fish and computes mask/keypoints/traits.
2. The ReID backend receives each crop and returns `reid_id` plus score.
3. The pipeline attaches that identity to the measurement instance as
   `reid_id`/`display_id`.
4. The original measurement visualization reads the injected identity and shows
   one property panel only.
5. `scripts/35_export_identity_observations.py` converts the result JSON files
   into a long-term identity-measurement table.

Do not draw a second ReID overlay panel. That creates duplicate ID boxes and
breaks the visual consistency of the measurement demo.

## Continual Learning Use

Use the exported CSV/JSONL as the source for review policies:

- `reid_status == unknown`: send crop to new-fish enrollment.
- low `reid_score`: send crop to manual review.
- high-quality known observations: add to the identity archive.
- `has_full_geometry == true`: use for growth-trajectory records.
- repeated reviewed samples for an old identity: queue for continual update.

`scripts/36_build_identity_profiles.py` implements this first-stage policy:

- `identity_profiles.json` summarizes each known fish, including observation
  count, frame span, cameras, median/mean body traits, and example crops.
- `unknown_enrollment_queue.csv` collects crops that should be reviewed for new
  identity creation.
- `manual_review_queue.csv` collects known-ID observations with low ReID score.
- `continual_learning_candidates.csv` collects high-quality old-identity samples
  suitable for gallery refresh or the next CADL/CLIP-ReID fine-tuning round.

The table is intentionally model-agnostic. It works with the current prototype
gallery, CADL/CLIP-ReID runtime, and future open-cohort identity memory.

# Data Folder

Put newly collected datasets here.

Expected structure:

```text
data/my_dataset/
  images/
  annotations/
  reference_crops/
    F001/
    F002/
```

The demo scripts generate:

```text
data/demo_dataset/
```

For real open-cohort work, prefer:

```powershell
python scripts/77_init_open_cohort_study_template.py --dataset data/your_open_cohort_study
```

If an existing measurement/detection dataset is already in COCO or RTMDet
instance format, import it with:

```powershell
python scripts/81_import_coco_to_open_cohort.py --coco-json path/to/instances.json --image-root path/to/images --output data/imported_open_cohort --identity-regex "fish_(?P<id>[0-9A-Za-z]+)"
```

If the measurement project contains many nested folders, first discover usable
assets with:

```powershell
python scripts/82_discover_measurement_assets.py --root path/to/measurement_project --output outputs/measurement_asset_discovery
```

Use the generated COCO candidate report to choose the correct annotation file
and image root before importing.

COCO polygon masks are preserved and converted into mask-derived geometry
summaries when available. This is useful for measurement visualization and
anatomy-canonicalized identity-field experiments, but it still does not create
true individual IDs.

After import, validate mask-derived geometry coverage with:

```powershell
python scripts/83_validate_mask_geometry_import.py --dataset data/imported_open_cohort --output-dir outputs/mask_geometry_validation
```

The validator reports whether segmentation polygons, mask area, major/minor
axes, and length/width keypoint proxies are present. It also flags pseudo IDs,
so a measurement-only archive is not accidentally treated as identity evidence.

Use pseudo-ID modes only for debugging the engineering pipeline. Real
open-cohort claims require stable individual fish IDs, session metadata,
tracklets, and new/retired cohort events.

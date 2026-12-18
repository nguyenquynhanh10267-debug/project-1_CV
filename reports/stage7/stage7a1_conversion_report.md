# Stage 7A.1 — Detection manifest to YOLO label conversion

- **Status:** BLOCKED
- **Run time (UTC):** 2026-11-07T15:19:59+00:00
- **Source manifest:** `data\processed\clean_v1\metadata\detection_manifest.csv`
- **Image manifest:** `data\processed\clean_v1\metadata\image_manifest.csv`
- **Official class mapping:** `data\processed\clean_v1\metadata\class_mapping.csv`
- **Output label root:** `data\processed\clean_v2_yolo\detection\labels`
- **Conversion:** preserve class ID; convert pixel `xyxy` to normalized YOLO `class_id x_center y_center width height` using manifest `img_w,img_h`.
- **Coordinate formulas:** `xc=(xmin+xmax)/(2*img_w)`, `yc=(ymin+ymax)/(2*img_h)`, `w=(xmax-xmin)/img_w`, `h=(ymax-ymin)/img_h`.
- No clipping, coordinate edits, split changes, image copies, test/unknown access, or source dataset modifications are performed.

## Source CSV schemas

- `detection_manifest.csv`: ``
- `image_manifest.csv`: ``
- `class_mapping.csv`: ``

## Counts

| Split | Images | Bounding boxes | Expected | Empty labels allowed by manifest |
|---|---:|---:|---:|---:|
| Train | NOT_RUN | 0 | 1,839 / 4,848 | NOT_RUN |
| Val | NOT_RUN | 0 | 355 / 805 | NOT_RUN |
| Total | NOT_RUN | 0 | 2,194 / 5,653 | NOT_RUN |

- Group overlap: `NOT_RUN`
- Source manifest SHA-256: `NOT_COMPUTED`
- Image manifest SHA-256: `NOT_COMPUTED`
- Dataset metadata test-access flag: `NOT_READ`

## Audit

- Issues recorded: **1** (see `stage7a1_conversion_errors.csv`).
- Image pairing, on-disk image inventory, image decoding and dimensions, manifest bbox counts, class mapping, split group disjointness, converted row format, normalized coordinates, and per-class counts are checked by the script.
- Labels are generated in a new staging directory and only published to `clean_v2_yolo` after the post-conversion audit passes.

Conversion did not publish the target label tree. Resolve the listed source issues and rerun after review; no invalid boxes are clipped or skipped.

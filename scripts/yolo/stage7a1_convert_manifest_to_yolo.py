"""Convert the clean_v1 detection manifest into a separate YOLO label tree."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "data" / "processed" / "clean_v1"
SOURCE_METADATA = SOURCE_ROOT / "metadata"
IMAGE_MANIFEST = SOURCE_METADATA / "image_manifest.csv"
DETECTION_MANIFEST = SOURCE_METADATA / "detection_manifest.csv"
CLASS_MAPPING = SOURCE_METADATA / "class_mapping.csv"
DATASET_METADATA = SOURCE_METADATA / "dataset_metadata.json"
OUTPUT_ROOT = ROOT / "data" / "processed" / "clean_v2_yolo"
REPORT_DIR = ROOT / "reports" / "stage7"
REPORT_FILE = REPORT_DIR / "stage7a1_conversion_report.md"
CLASS_COUNTS_FILE = REPORT_DIR / "stage7a1_per_class_counts.csv"
ERRORS_FILE = REPORT_DIR / "stage7a1_conversion_errors.csv"

EXPECTED_SPLIT_COUNTS = {
    "train": {"images": 1839, "boxes": 4848},
    "val": {"images": 355, "boxes": 805},
}
EXPECTED_CLASS_IDS = set(range(52))
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_FIELDS = {
    "filename", "split", "split_original", "group_id", "n_bbox",
    "width", "height", "image_path",
}
ANNOTATION_FIELDS = {
    "filename", "split", "group_id", "image_path", "class_id", "class_name",
    "xmin", "ymin", "xmax", "ymax", "img_w", "img_h",
}
CLASS_FIELDS = {
    "class_id", "name_vi", "name_en", "train_bboxes", "val_bboxes",
}
ERROR_FIELDS = ["stage", "split", "filename", "class_id", "detail"]
CLASS_COUNT_FIELDS = [
    "class_id", "name_vi", "name_en",
    "train_mapping_boxes", "val_mapping_boxes",
    "train_manifest_boxes", "train_yolo_boxes",
    "val_manifest_boxes", "val_yolo_boxes",
    "counts_match",
]


class AuditIssue(Exception):
    """Raised when source or converted data fails a strict integrity check."""


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_issue(
    issues: list[dict[str, Any]],
    stage: str,
    detail: str,
    split: str = "",
    filename: str = "",
    class_id: Any = "",
) -> None:
    issues.append({
        "stage": stage,
        "split": split,
        "filename": filename,
        "class_id": class_id,
        "detail": detail,
    })


def safe_relative_path(path_value: str, expected_root: Path) -> Path:
    path = (SOURCE_ROOT / Path(path_value)).resolve()
    if not path.is_relative_to(expected_root.resolve()):
        raise ValueError(f"Manifest path escapes expected split directory: {path_value}")
    return path


def normalized_label(box: dict[str, Any]) -> tuple[float, float, float, float]:
    image_width = float(box["img_w"])
    image_height = float(box["img_h"])
    xmin, ymin = float(box["xmin"]), float(box["ymin"])
    xmax, ymax = float(box["xmax"]), float(box["ymax"])
    return (
        (xmin + xmax) / (2.0 * image_width),
        (ymin + ymax) / (2.0 * image_height),
        (xmax - xmin) / image_width,
        (ymax - ymin) / image_height,
    )


def parse_int(value: str, field: str) -> int:
    try:
        parsed = int(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{field} must be an integer: {value!r}") from error
    return parsed


def parse_float(value: str, field: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite.")
    return parsed


def load_source(
    issues: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[int, dict[str, Any]],
    dict[str, Any],
    dict[int, Counter[str]],
    dict[str, Any],
]:
    for path in (IMAGE_MANIFEST, DETECTION_MANIFEST, CLASS_MAPPING, DATASET_METADATA):
        if not path.is_file():
            add_issue(issues, "source", f"Required source file is missing: {path}")
    if issues:
        raise AuditIssue("Required source inputs are missing.")

    image_fields, image_rows = read_csv(IMAGE_MANIFEST)
    annotation_fields, annotation_rows = read_csv(DETECTION_MANIFEST)
    class_fields, class_rows = read_csv(CLASS_MAPPING)
    if not IMAGE_FIELDS.issubset(image_fields):
        add_issue(
            issues, "schema",
            f"image_manifest.csv missing fields: {sorted(IMAGE_FIELDS - set(image_fields))}",
        )
    if not ANNOTATION_FIELDS.issubset(annotation_fields):
        add_issue(
            issues, "schema",
            f"detection_manifest.csv missing fields: {sorted(ANNOTATION_FIELDS - set(annotation_fields))}",
        )
    if not CLASS_FIELDS.issubset(class_fields):
        add_issue(
            issues, "schema",
            f"class_mapping.csv missing fields: {sorted(CLASS_FIELDS - set(class_fields))}",
        )
    if issues:
        raise AuditIssue("Source CSV schema validation failed.")

    dataset_metadata = json.loads(DATASET_METADATA.read_text(encoding="utf-8"))
    if (
        dataset_metadata.get("dataset_version") != "clean_v1"
        or dataset_metadata.get("test_accessed") is not False
        or dataset_metadata.get("group_intersection_train_val") != 0
        or set(dataset_metadata.get("class_ids", [])) != EXPECTED_CLASS_IDS
    ):
        add_issue(
            issues, "provenance",
            "Dataset metadata does not attest clean_v1, 52 classes, train-only source, "
            "group-disjoint splits, and no test access.",
        )
        raise AuditIssue("Dataset provenance validation failed.")

    class_mapping: dict[int, dict[str, Any]] = {}
    for row in class_rows:
        try:
            class_id = parse_int(row["class_id"], "class_id")
        except (ValueError, TypeError) as error:
            add_issue(issues, "class_mapping", str(error), class_id=row.get("class_id", ""))
            continue
        if class_id in class_mapping:
            add_issue(issues, "class_mapping", "Duplicate class ID in class_mapping.csv.", class_id=class_id)
            continue
        try:
            class_mapping[class_id] = {
                "name_vi": row["name_vi"],
                "name_en": row["name_en"],
                "train_bboxes": parse_int(row["train_bboxes"], "train_bboxes"),
                "val_bboxes": parse_int(row["val_bboxes"], "val_bboxes"),
            }
        except ValueError as error:
            add_issue(issues, "class_mapping", str(error), class_id=class_id)
    if set(class_mapping) != EXPECTED_CLASS_IDS:
        add_issue(
            issues, "class_mapping",
            f"Expected class IDs 0..51; found {sorted(class_mapping)}.",
        )

    images: dict[str, dict[str, dict[str, Any]]] = {
        "train": {},
        "val": {},
    }
    label_stems: dict[str, dict[str, str]] = {"train": {}, "val": {}}
    manifest_box_counts: dict[tuple[str, str], int] = Counter()
    group_ids: dict[str, set[str]] = {"train": set(), "val": set()}
    for row in image_rows:
        split = row["split"]
        filename = row["filename"]
        if split not in images:
            add_issue(issues, "image_manifest", "Split must be train or val.", split, filename)
            continue
        if row["split_original"] != "train":
            add_issue(issues, "provenance", "Image is not from confirmed original train.", split, filename)
        if Path(filename).name != filename or Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
            add_issue(issues, "image_manifest", "Invalid image filename.", split, filename)
            continue
        if filename in images[split]:
            add_issue(issues, "image_manifest", "Duplicate filename in image manifest.", split, filename)
            continue
        stem = Path(filename).stem
        if stem in label_stems[split]:
            add_issue(
                issues, "image_manifest",
                f"Two image filenames map to the same YOLO label name: "
                f"{label_stems[split][stem]} and {filename}.",
                split, filename,
            )
            continue
        label_stems[split][stem] = filename
        try:
            width = parse_int(row["width"], "width")
            height = parse_int(row["height"], "height")
            expected_bbox_count = parse_int(row["n_bbox"], "n_bbox")
            image_path = safe_relative_path(
                row["image_path"], SOURCE_ROOT / "detection" / "images" / split
            )
        except (ValueError, TypeError) as error:
            add_issue(issues, "image_manifest", str(error), split, filename)
            continue
        expected_relative_path = Path("detection") / "images" / split / filename
        if Path(row["image_path"]) != expected_relative_path:
            add_issue(
                issues, "image_manifest",
                f"image_path must be {expected_relative_path}.",
                split, filename,
            )
        if width <= 0 or height <= 0 or expected_bbox_count < 0:
            add_issue(issues, "image_manifest", "Invalid image dimensions or bbox count.", split, filename)
        if not image_path.is_file():
            add_issue(issues, "missing_image", "Image file is missing.", split, filename)
        else:
            decoded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if decoded is None or decoded.size == 0:
                add_issue(issues, "corrupt_image", "cv2.imread could not decode image.", split, filename)
            elif decoded.shape[1] != width or decoded.shape[0] != height:
                add_issue(
                    issues, "image_dimensions",
                    f"Manifest is {width}x{height}, decoded image is "
                    f"{decoded.shape[1]}x{decoded.shape[0]}.",
                    split, filename,
                )
        images[split][filename] = {
            "filename": filename,
            "split": split,
            "group_id": row["group_id"],
            "n_bbox": expected_bbox_count,
            "width": width,
            "height": height,
            "image_path": image_path,
        }
        group_ids[split].add(row["group_id"])

    train_group_overlap = group_ids["train"] & group_ids["val"]
    if train_group_overlap:
        add_issue(
            issues, "group_leakage",
            f"Train/validation group overlap: {sorted(train_group_overlap)}",
        )

    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        if len(images[split]) != expected["images"]:
            add_issue(
                issues, "image_count",
                f"Expected {expected['images']} images, found {len(images[split])}.",
                split,
            )
        split_dir = SOURCE_ROOT / "detection" / "images" / split
        if not split_dir.is_dir():
            add_issue(issues, "missing_image_directory", f"Missing image directory: {split_dir}", split)
        else:
            actual_names = {
                path.name for path in split_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            }
            manifest_names = set(images[split])
            for filename in sorted(actual_names - manifest_names):
                add_issue(issues, "unlisted_image", "Image exists on disk but not in image_manifest.csv.", split, filename)
            for filename in sorted(manifest_names - actual_names):
                add_issue(issues, "missing_image", "Image manifest entry has no image file.", split, filename)

    annotations: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    class_counts: dict[int, Counter[str]] = {
        class_id: Counter() for class_id in EXPECTED_CLASS_IDS
    }
    for row in annotation_rows:
        split = row["split"]
        filename = row["filename"]
        if split not in images:
            add_issue(issues, "annotation", "Split must be train or val.", split, filename, row.get("class_id", ""))
            continue
        image = images[split].get(filename)
        if image is None:
            add_issue(issues, "annotation_pairing", "Annotation has no corresponding image manifest entry.", split, filename, row.get("class_id", ""))
            continue
        try:
            class_id = parse_int(row["class_id"], "class_id")
            xmin = parse_float(row["xmin"], "xmin")
            ymin = parse_float(row["ymin"], "ymin")
            xmax = parse_float(row["xmax"], "xmax")
            ymax = parse_float(row["ymax"], "ymax")
            img_w = parse_int(row["img_w"], "img_w")
            img_h = parse_int(row["img_h"], "img_h")
        except (ValueError, TypeError) as error:
            add_issue(issues, "annotation", str(error), split, filename, row.get("class_id", ""))
            continue
        if class_id not in EXPECTED_CLASS_IDS:
            add_issue(issues, "class_id", "Class ID must be an integer in [0,51].", split, filename, class_id)
            continue
        if (
            row["image_path"] != f"detection/images/{split}/{filename}"
            or row["group_id"] != image["group_id"]
        ):
            add_issue(issues, "annotation_pairing", "Annotation image_path/group_id differs from image manifest.", split, filename, class_id)
        if class_id not in class_mapping:
            add_issue(issues, "class_mapping", "Annotation class ID is absent from official class mapping.", split, filename, class_id)
        elif row["class_name"] != class_mapping[class_id]["name_en"]:
            add_issue(issues, "class_mapping", "Annotation class_name differs from official class_mapping.csv.", split, filename, class_id)
        if img_w != image["width"] or img_h != image["height"]:
            add_issue(
                issues, "annotation_dimensions",
                f"Annotation dimensions {img_w}x{img_h} differ from image manifest "
                f"{image['width']}x{image['height']}.",
                split, filename, class_id,
            )
        if not (0 <= xmin < xmax <= img_w and 0 <= ymin < ymax <= img_h):
            add_issue(
                issues, "invalid_bbox",
                f"Invalid pixel bbox [{xmin}, {ymin}, {xmax}, {ymax}] "
                f"for image {img_w}x{img_h}; no clipping or correction applied.",
                split, filename, class_id,
            )
            continue
        box = {
            "class_id": class_id,
            "class_name": row["class_name"],
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "img_w": img_w,
            "img_h": img_h,
        }
        annotations[(split, filename)].append(box)
        manifest_box_counts[(split, class_id)] += 1
        class_counts[class_id][f"{split}_manifest_boxes"] += 1

    for split, image_by_name in images.items():
        for filename, image in image_by_name.items():
            count = len(annotations[(split, filename)])
            if count != image["n_bbox"]:
                add_issue(
                    issues, "annotation_count",
                    f"image_manifest n_bbox={image['n_bbox']}, detection_manifest rows={count}.",
                    split, filename,
                )

    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        total_boxes = sum(
            len(boxes) for (box_split, _), boxes in annotations.items()
            if box_split == split
        )
        if total_boxes != expected["boxes"]:
            add_issue(
                issues, "bbox_count",
                f"Expected {expected['boxes']} boxes, found {total_boxes}.",
                split,
            )
    if set(class_id for _, class_id in manifest_box_counts) != EXPECTED_CLASS_IDS:
        add_issue(issues, "class_coverage", "Detection manifest does not contain all 52 class IDs.")
    for class_id in EXPECTED_CLASS_IDS & set(class_mapping):
        if (
            class_mapping[class_id]["train_bboxes"]
            != class_counts[class_id]["train_manifest_boxes"]
            or class_mapping[class_id]["val_bboxes"]
            != class_counts[class_id]["val_manifest_boxes"]
        ):
            add_issue(
                issues, "class_mapping_counts",
                "Per-class detection counts differ from metadata/class_mapping.csv.",
                class_id=class_id,
            )

    return (
        images,
        annotations,
        class_mapping,
        dataset_metadata,
        class_counts,
        {
            "image_manifest_fields": image_fields,
            "detection_manifest_fields": annotation_fields,
            "class_mapping_fields": class_fields,
            "image_manifest_rows": len(image_rows),
            "detection_manifest_rows": len(annotation_rows),
            "class_mapping_rows": len(class_rows),
            "group_intersection_count": len(train_group_overlap),
        },
    )


def format_yolo_row(box: dict[str, Any]) -> str:
    x_center, y_center, width, height = normalized_label(box)
    return (
        f"{box['class_id']} {x_center:.12g} {y_center:.12g} "
        f"{width:.12g} {height:.12g}"
    )


def validate_staged_labels(
    staging_root: Path,
    images: dict[str, dict[str, dict[str, Any]]],
    annotations: dict[tuple[str, str], list[dict[str, Any]]],
    class_counts: dict[int, Counter[str]],
    issues: list[dict[str, Any]],
) -> dict[int, Counter[str]]:
    converted_counts: dict[int, Counter[str]] = {
        class_id: Counter() for class_id in EXPECTED_CLASS_IDS
    }
    for split, image_by_name in images.items():
        labels_dir = staging_root / "detection" / "labels" / split
        expected_filenames = {
            Path(filename).stem + ".txt" for filename in image_by_name
        }
        actual_filenames = {path.name for path in labels_dir.glob("*.txt")}
        if actual_filenames != expected_filenames:
            add_issue(
                issues, "post_conversion_pairing",
                f"Label filename mismatch; missing={sorted(expected_filenames - actual_filenames)}, "
                f"extra={sorted(actual_filenames - expected_filenames)}.",
                split,
            )
        for filename in image_by_name:
            label_path = labels_dir / f"{Path(filename).stem}.txt"
            if not label_path.is_file():
                add_issue(issues, "post_conversion_missing_label", "Expected label file is missing.", split, filename)
                continue
            expected_boxes = annotations[(split, filename)]
            lines = label_path.read_text(encoding="utf-8").splitlines()
            if len(lines) != len(expected_boxes):
                add_issue(
                    issues, "post_conversion_box_count",
                    f"Expected {len(expected_boxes)} rows, found {len(lines)}.",
                    split, filename,
                )
                continue
            for line_number, (line, source_box) in enumerate(
                zip(lines, expected_boxes, strict=True), start=1
            ):
                fields = line.split()
                if len(fields) != 5:
                    add_issue(
                        issues, "post_conversion_format",
                        f"Line {line_number} must contain exactly five fields.",
                        split, filename, source_box["class_id"],
                    )
                    continue
                try:
                    class_id = parse_int(fields[0], "class_id")
                    coords = [parse_float(value, "coordinate") for value in fields[1:]]
                except (ValueError, TypeError) as error:
                    add_issue(issues, "post_conversion_format", str(error), split, filename, source_box["class_id"])
                    continue
                if class_id not in EXPECTED_CLASS_IDS:
                    add_issue(issues, "post_conversion_class_id", "Class ID outside [0,51].", split, filename, class_id)
                    continue
                if class_id != source_box["class_id"]:
                    add_issue(
                        issues, "post_conversion_class_id",
                        f"Converted class {class_id} differs from source class {source_box['class_id']}.",
                        split, filename, class_id,
                    )
                x_center, y_center, width, height = coords
                if any(value < 0.0 or value > 1.0 for value in coords):
                    add_issue(issues, "post_conversion_bounds", f"Coordinates outside [0,1]: {coords}.", split, filename, class_id)
                    continue
                if width <= 0.0 or height <= 0.0:
                    add_issue(issues, "post_conversion_bounds", "Normalized width/height must be positive.", split, filename, class_id)
                    continue
                if (
                    x_center - width / 2.0 < 0.0
                    or y_center - height / 2.0 < 0.0
                    or x_center + width / 2.0 > 1.0
                    or y_center + height / 2.0 > 1.0
                ):
                    add_issue(issues, "post_conversion_bounds", "Normalized box edges exceed image bounds.", split, filename, class_id)
                    continue
                expected_values = normalized_label(source_box)
                if not np_allclose(coords, expected_values):
                    add_issue(
                        issues, "post_conversion_integrity",
                        f"Converted values {coords} differ from manifest conversion "
                        f"{expected_values}.",
                        split, filename, class_id,
                    )
                converted_counts[class_id][f"{split}_yolo_boxes"] += 1
    for class_id in EXPECTED_CLASS_IDS:
        for split in ("train", "val"):
            expected_count = class_counts[class_id][f"{split}_manifest_boxes"]
            actual_count = converted_counts[class_id][f"{split}_yolo_boxes"]
            if expected_count != actual_count:
                add_issue(
                    issues, "post_conversion_class_count",
                    f"{split} class count: manifest={expected_count}, converted={actual_count}.",
                    split, class_id=class_id,
                )
    return converted_counts


def np_allclose(actual: list[float], expected: tuple[float, ...]) -> bool:
    return len(actual) == len(expected) and all(
        math.isclose(value, expected_value, rel_tol=1e-11, abs_tol=1e-12)
        for value, expected_value in zip(actual, expected, strict=True)
    )


def build_class_count_rows(
    class_mapping: dict[int, dict[str, Any]],
    class_counts: dict[int, Counter[str]],
    converted_counts: dict[int, Counter[str]] | None,
) -> list[dict[str, Any]]:
    rows = []
    for class_id in sorted(EXPECTED_CLASS_IDS):
        train_manifest = class_counts[class_id]["train_manifest_boxes"]
        val_manifest = class_counts[class_id]["val_manifest_boxes"]
        train_yolo = (
            converted_counts[class_id]["train_yolo_boxes"]
            if converted_counts is not None else ""
        )
        val_yolo = (
            converted_counts[class_id]["val_yolo_boxes"]
            if converted_counts is not None else ""
        )
        rows.append({
            "class_id": class_id,
            "name_vi": class_mapping.get(class_id, {}).get("name_vi", ""),
            "name_en": class_mapping.get(class_id, {}).get("name_en", ""),
            "train_mapping_boxes": class_mapping.get(class_id, {}).get("train_bboxes", ""),
            "val_mapping_boxes": class_mapping.get(class_id, {}).get("val_bboxes", ""),
            "train_manifest_boxes": train_manifest,
            "train_yolo_boxes": train_yolo,
            "val_manifest_boxes": val_manifest,
            "val_yolo_boxes": val_yolo,
            "counts_match": (
                train_manifest == train_yolo and val_manifest == val_yolo
                if converted_counts is not None else "NOT_RUN"
            ),
        })
    return rows


def write_reports(
    status: str,
    issues: list[dict[str, Any]],
    schema: dict[str, Any],
    images: dict[str, dict[str, dict[str, Any]]] | None = None,
    annotations: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
    class_mapping: dict[int, dict[str, Any]] | None = None,
    class_counts: dict[int, Counter[str]] | None = None,
    converted_counts: dict[int, Counter[str]] | None = None,
    dataset_metadata: dict[str, Any] | None = None,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(ERRORS_FILE, issues, ERROR_FIELDS)
    if class_mapping is not None and class_counts is not None:
        write_csv(
            CLASS_COUNTS_FILE,
            build_class_count_rows(class_mapping, class_counts, converted_counts),
            CLASS_COUNT_FIELDS,
        )

    image_counts = {
        split: len(rows) for split, rows in (images or {}).items()
    }
    box_counts = {
        split: sum(
            len(boxes) for (box_split, _), boxes in (annotations or {}).items()
            if box_split == split
        )
        for split in ("train", "val")
    }
    empty_label_counts = {
        split: sum(
            1 for filename in image_by_name
            if not (annotations or {}).get((split, filename), [])
        )
        for split, image_by_name in (images or {}).items()
    }
    report_lines = [
        "# Stage 7A.1 — Detection manifest to YOLO label conversion",
        "",
        f"- **Status:** {status}",
        f"- **Run time (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- **Source manifest:** `{DETECTION_MANIFEST.relative_to(ROOT)}`",
        f"- **Image manifest:** `{IMAGE_MANIFEST.relative_to(ROOT)}`",
        f"- **Official class mapping:** `{CLASS_MAPPING.relative_to(ROOT)}`",
        f"- **Output label root:** `{(OUTPUT_ROOT / 'detection' / 'labels').relative_to(ROOT)}`",
        "- **Conversion:** preserve class ID; convert pixel `xyxy` to normalized YOLO "
          "`class_id x_center y_center width height` using manifest `img_w,img_h`.",
        "- **Coordinate formulas:** `xc=(xmin+xmax)/(2*img_w)`, "
          "`yc=(ymin+ymax)/(2*img_h)`, `w=(xmax-xmin)/img_w`, "
          "`h=(ymax-ymin)/img_h`.",
        "- No clipping, coordinate edits, split changes, image copies, test/unknown access, "
          "or source dataset modifications are performed.",
        "",
        "## Source CSV schemas",
        "",
        f"- `detection_manifest.csv`: `{', '.join(schema.get('detection_manifest_fields', []))}`",
        f"- `image_manifest.csv`: `{', '.join(schema.get('image_manifest_fields', []))}`",
        f"- `class_mapping.csv`: `{', '.join(schema.get('class_mapping_fields', []))}`",
        "",
        "## Counts",
        "",
        "| Split | Images | Bounding boxes | Expected | Empty labels allowed by manifest |",
        "|---|---:|---:|---:|---:|",
        f"| Train | {image_counts.get('train', 'NOT_RUN')} | {box_counts['train']} | 1,839 / 4,848 | {empty_label_counts.get('train', 'NOT_RUN')} |",
        f"| Val | {image_counts.get('val', 'NOT_RUN')} | {box_counts['val']} | 355 / 805 | {empty_label_counts.get('val', 'NOT_RUN')} |",
        f"| Total | {sum(image_counts.values()) if image_counts else 'NOT_RUN'} | {sum(box_counts.values())} | 2,194 / 5,653 | {sum(empty_label_counts.values()) if empty_label_counts else 'NOT_RUN'} |",
        "",
        f"- Group overlap: `{schema.get('group_intersection_count', 'NOT_RUN')}`",
        f"- Source manifest SHA-256: `{schema.get('detection_manifest_sha256', 'NOT_COMPUTED')}`",
        f"- Image manifest SHA-256: `{schema.get('image_manifest_sha256', 'NOT_COMPUTED')}`",
        f"- Dataset metadata test-access flag: `{dataset_metadata.get('test_accessed', 'NOT_READ') if dataset_metadata else 'NOT_READ'}`",
        "",
        "## Audit",
        "",
        f"- Issues recorded: **{len(issues)}** (see `stage7a1_conversion_errors.csv`).",
        "- Image pairing, on-disk image inventory, image decoding and dimensions, "
          "manifest bbox counts, class mapping, split group disjointness, converted row "
          "format, normalized coordinates, and per-class counts are checked by the script.",
        "- Labels are generated in a new staging directory and only published to "
          "`clean_v2_yolo` after the post-conversion audit passes.",
        "",
    ]
    if status == "NOT_RUN":
        report_lines += [
            "The conversion has **not** been executed. Counts above describe the source "
            "manifest only; no YOLO label files have been produced or post-conversion "
            "verified. Run the command supplied with this report to perform the audit "
            "and conversion.",
            "",
        ]
    elif status != "PASS":
        report_lines += [
            "Conversion did not publish the target label tree. Resolve the listed source "
            "issues and rerun after review; no invalid boxes are clipped or skipped.",
            "",
        ]
    else:
        report_lines += [
            "All source and post-conversion checks passed. The new label tree contains "
            "every annotation row from the validated source manifest.",
            "",
        ]
    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")


def run_conversion() -> int:
    issues: list[dict[str, Any]] = []
    schema: dict[str, Any] = {}
    images = None
    annotations = None
    class_mapping = None
    class_counts = None
    converted_counts = None
    dataset_metadata = None
    staging_root: Path | None = None

    if OUTPUT_ROOT.exists():
        add_issue(
            issues, "output_conflict",
            f"Refusing to overwrite existing output directory: {OUTPUT_ROOT}",
        )
        write_reports("BLOCKED", issues, schema)
        print(f"ERROR: {issues[-1]['detail']}", file=sys.stderr)
        return 2

    try:
        missing_inputs = [
            path for path in (IMAGE_MANIFEST, DETECTION_MANIFEST, CLASS_MAPPING, DATASET_METADATA)
            if not path.is_file()
        ]
        if missing_inputs:
            for path in missing_inputs:
                add_issue(issues, "source", f"Required source file is missing: {path}")
            write_reports("BLOCKED", issues, schema)
            return 2
        schema["detection_manifest_sha256"] = sha256_file(DETECTION_MANIFEST)
        schema["image_manifest_sha256"] = sha256_file(IMAGE_MANIFEST)
        (
            images,
            annotations,
            class_mapping,
            dataset_metadata,
            class_counts,
            loaded_schema,
        ) = load_source(issues)
        schema.update(loaded_schema)
        if issues:
            raise AuditIssue("Source audit failed.")

        temp_dir = Path(tempfile.mkdtemp(
            prefix=".clean_v2_yolo_staging_",
            dir=str(OUTPUT_ROOT.parent),
        ))
        staging_root = temp_dir
        for split, image_by_name in images.items():
            label_dir = staging_root / "detection" / "labels" / split
            label_dir.mkdir(parents=True, exist_ok=True)
            for filename in image_by_name:
                boxes = annotations[(split, filename)]
                target_file = label_dir / f"{Path(filename).stem}.txt"
                lines = [format_yolo_row(box) for box in boxes]
                target_file.write_text(
                    "\n".join(lines) + ("\n" if lines else ""),
                    encoding="utf-8",
                )

        converted_counts = validate_staged_labels(
            staging_root, images, annotations, class_counts, issues
        )
        for split, expected in EXPECTED_SPLIT_COUNTS.items():
            expected_label_names = {
                Path(filename).stem + ".txt" for filename in images[split]
            }
            actual_label_names = {
                path.name
                for path in (staging_root / "detection" / "labels" / split).glob("*.txt")
            }
            if len(actual_label_names) != expected["images"]:
                add_issue(
                    issues, "post_conversion_image_count",
                    f"Expected {expected['images']} label files, found {len(actual_label_names)}.",
                    split,
                )
            if actual_label_names != expected_label_names:
                add_issue(issues, "post_conversion_pairing", "Label/image filename sets differ.", split)
            converted_total = sum(
                converted_counts[class_id][f"{split}_yolo_boxes"]
                for class_id in EXPECTED_CLASS_IDS
            )
            if converted_total != expected["boxes"]:
                add_issue(
                    issues, "post_conversion_box_count",
                    f"Expected {expected['boxes']} boxes, found {converted_total}.",
                    split,
                )
        if issues:
            raise AuditIssue("Post-conversion audit failed.")

        conversion_metadata = {
            "dataset_version": "clean_v2_yolo",
            "source_dataset_version": "clean_v1",
            "source_original_split": "train",
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_manifest": str(DETECTION_MANIFEST.relative_to(ROOT)),
            "source_image_manifest": str(IMAGE_MANIFEST.relative_to(ROOT)),
            "class_mapping": str(CLASS_MAPPING.relative_to(ROOT)),
            "source_manifest_sha256": schema["detection_manifest_sha256"],
            "source_image_manifest_sha256": schema["image_manifest_sha256"],
            "train_images": len(images["train"]),
            "val_images": len(images["val"]),
            "train_boxes": sum(class_counts[c]["train_manifest_boxes"] for c in EXPECTED_CLASS_IDS),
            "val_boxes": sum(class_counts[c]["val_manifest_boxes"] for c in EXPECTED_CLASS_IDS),
            "class_ids": sorted(EXPECTED_CLASS_IDS),
            "group_intersection_train_val": schema["group_intersection_count"],
            "test_accessed": False,
            "unknown_accessed": False,
            "source_images_modified": False,
            "source_dataset_modified": False,
            "bbox_clipping_or_modification": False,
        }
        (staging_root / "conversion_metadata.json").write_text(
            json.dumps(conversion_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staging_root, OUTPUT_ROOT)
        staging_root = None
        write_reports(
            "PASS", issues, schema, images, annotations, class_mapping,
            class_counts, converted_counts, dataset_metadata,
        )
        print(f"Conversion and audit passed: {OUTPUT_ROOT}")
        print(f"Reports written to: {REPORT_DIR}")
        return 0
    except AuditIssue as error:
        print(f"ERROR: {error}", file=sys.stderr)
        write_reports(
            "BLOCKED", issues, schema, images, annotations, class_mapping,
            class_counts, converted_counts, dataset_metadata,
        )
        return 2
    finally:
        if staging_root is not None and staging_root.exists():
            shutil.rmtree(staging_root)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and convert clean_v1 detection_manifest.csv to a new YOLO label tree."
    )
    parser.add_argument(
        "--confirm-conversion",
        action="store_true",
        help="Required acknowledgement before writing clean_v2_yolo and Stage 7A.1 reports.",
    )
    args = parser.parse_args()
    if not args.confirm_conversion:
        parser.error(
            "Conversion is disabled unless you explicitly pass --confirm-conversion."
        )
    raise SystemExit(run_conversion())


if __name__ == "__main__":
    main()

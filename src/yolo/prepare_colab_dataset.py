"""Package the verified clean traffic-sign dataset for Google Colab."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "data" / "processed" / "clean_v1"
YOLO_ROOT = ROOT / "data" / "processed" / "clean_v2_yolo"
IMAGE_MANIFEST = SOURCE_ROOT / "metadata" / "image_manifest.csv"
ANNOTATION_MANIFEST = SOURCE_ROOT / "metadata" / "detection_manifest.csv"
CLASS_MAPPING = SOURCE_ROOT / "metadata" / "class_mapping.csv"
DATASET_METADATA = SOURCE_ROOT / "metadata" / "dataset_metadata.json"
CONVERSION_METADATA = YOLO_ROOT / "conversion_metadata.json"
CONVERSION_REPORT = ROOT / "reports" / "stage7" / "stage7a1_conversion_report.md"
VERIFICATION_REPORT = ROOT / "reports" / "stage7" / "stage7a2_verification_report.md"
REPORT_DIR = ROOT / "reports" / "stage7"

PACKAGE_DIR = ROOT / "data" / "processed" / "yolo_clean_dataset"
ARCHIVE_PATH = ROOT / "data" / "processed" / "yolo_clean_dataset.zip"
PACKAGE_REPORT = REPORT_DIR / "stage7b_dataset_package_report.md"
EXPECTED = {
    "train": {"images": 1839, "boxes": 4848},
    "val": {"images": 355, "boxes": 805},
}
CLASS_IDS = set(range(52))
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class PackageValidationError(RuntimeError):
    """Raised when source data or packaged files fail integrity checks."""


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise PackageValidationError(f"CSV has no header: {path}")
        return list(reader)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_official_classes() -> dict[int, dict[str, Any]]:
    rows = read_csv(CLASS_MAPPING)
    classes: dict[int, dict[str, Any]] = {}
    for row in rows:
        class_id = int(row["class_id"])
        if class_id in classes:
            raise PackageValidationError(f"Duplicate official class ID: {class_id}")
        classes[class_id] = {
            "name_vi": row["name_vi"],
            "name_en": row["name_en"],
            "train_bboxes": int(row["train_bboxes"]),
            "val_bboxes": int(row["val_bboxes"]),
        }
    if set(classes) != CLASS_IDS:
        raise PackageValidationError("Official mapping must contain class IDs 0..51.")
    return classes


def validate_source() -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[int, str],
    dict[int, Counter[str]],
    dict[str, Any],
]:
    required = (
        IMAGE_MANIFEST,
        ANNOTATION_MANIFEST,
        CLASS_MAPPING,
        DATASET_METADATA,
        CONVERSION_METADATA,
        CONVERSION_REPORT,
        VERIFICATION_REPORT,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise PackageValidationError("Missing required verified inputs:\n" + "\n".join(map(str, missing)))

    dataset_metadata = json.loads(DATASET_METADATA.read_text(encoding="utf-8"))
    conversion_metadata = json.loads(CONVERSION_METADATA.read_text(encoding="utf-8"))
    if (
        dataset_metadata.get("dataset_version") != "clean_v1"
        or dataset_metadata.get("test_accessed") is not False
        or conversion_metadata.get("dataset_version") != "clean_v2_yolo"
        or conversion_metadata.get("test_accessed") is not False
        or conversion_metadata.get("unknown_accessed") is not False
        or conversion_metadata.get("group_intersection_train_val") != 0
    ):
        raise PackageValidationError("Dataset provenance/version checks failed.")
    if "**Status:** PASS" not in CONVERSION_REPORT.read_text(encoding="utf-8"):
        raise PackageValidationError("Stage 7A.1 conversion report is not PASS.")
    if "**PASS**" not in VERIFICATION_REPORT.read_text(encoding="utf-8"):
        raise PackageValidationError("Stage 7A.2 verification report is not PASS.")
    if (
        conversion_metadata.get("source_manifest_sha256") != sha256_file(ANNOTATION_MANIFEST)
        or conversion_metadata.get("source_image_manifest_sha256") != sha256_file(IMAGE_MANIFEST)
    ):
        raise PackageValidationError("Clean source manifests differ from verified conversion provenance.")

    class_names = load_official_classes()
    image_rows = read_csv(IMAGE_MANIFEST)
    annotation_rows = read_csv(ANNOTATION_MANIFEST)
    images: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "val": {}}
    annotations: dict[tuple[str, str], list[dict[str, Any]]] = {}
    groups: dict[str, set[str]] = {"train": set(), "val": set()}

    for row in image_rows:
        split = row["split"]
        filename = row["filename"]
        if split not in images or row["split_original"] != "train":
            raise PackageValidationError(f"Disallowed split/provenance in image manifest: {filename}.")
        if Path(filename).name != filename or Path(filename).suffix.lower() not in SUPPORTED_IMAGES:
            raise PackageValidationError(f"Unsafe or unsupported image filename: {filename}.")
        if filename in images[split]:
            raise PackageValidationError(f"Duplicate image manifest entry: {split}/{filename}.")
        if row["image_path"] != f"detection/images/{split}/{filename}":
            raise PackageValidationError(f"Unexpected clean image path: {row['image_path']}.")
        image_path = SOURCE_ROOT / row["image_path"]
        if not image_path.is_file():
            raise PackageValidationError(f"Missing clean image: {image_path}")
        image = {
            "filename": filename,
            "split": split,
            "group_id": row["group_id"],
            "n_bbox": int(row["n_bbox"]),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "path": image_path,
        }
        images[split][filename] = image
        groups[split].add(row["group_id"])

    overlap = groups["train"] & groups["val"]
    if overlap:
        raise PackageValidationError(f"Train/validation group leakage: {sorted(overlap)}")
    for split, expected in EXPECTED.items():
        if len(images[split]) != expected["images"]:
            raise PackageValidationError(
                f"{split} images={len(images[split])}, expected {expected['images']}."
            )
        image_dir = SOURCE_ROOT / "detection" / "images" / split
        actual_names = {
            path.name for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGES
        }
        if actual_names != set(images[split]):
            raise PackageValidationError(f"{split} on-disk image list differs from manifest.")

    annotations = {(split, filename): [] for split in images for filename in images[split]}
    counts: dict[int, Counter[str]] = {class_id: Counter() for class_id in CLASS_IDS}
    for row in annotation_rows:
        split = row["split"]
        filename = row["filename"]
        if split not in images or filename not in images[split]:
            raise PackageValidationError(f"Annotation has no clean image pair: {split}/{filename}.")
        if row["image_path"] != f"detection/images/{split}/{filename}":
            raise PackageValidationError(f"Unexpected annotation image path: {row['image_path']}.")
        if row["group_id"] != images[split][filename]["group_id"]:
            raise PackageValidationError(f"Group mismatch for annotation {filename}.")
        class_id = int(row["class_id"])
        if class_id not in CLASS_IDS or row["class_name"] != class_names[class_id]["name_en"]:
            raise PackageValidationError(f"Invalid class mapping in annotation {filename}.")
        box = {
            "class_id": class_id,
            "xmin": float(row["xmin"]),
            "ymin": float(row["ymin"]),
            "xmax": float(row["xmax"]),
            "ymax": float(row["ymax"]),
            "img_w": int(row["img_w"]),
            "img_h": int(row["img_h"]),
        }
        image = images[split][filename]
        if box["img_w"] != image["width"] or box["img_h"] != image["height"]:
            raise PackageValidationError(f"Source annotation dimensions mismatch for {filename}.")
        if not (
            0 <= box["xmin"] < box["xmax"] <= box["img_w"]
            and 0 <= box["ymin"] < box["ymax"] <= box["img_h"]
        ):
            raise PackageValidationError(f"Invalid source bbox; no corrections allowed: {filename}.")
        annotations[(split, filename)].append(box)
        counts[class_id][f"{split}_manifest"] += 1

    for split, expected in EXPECTED.items():
        total_boxes = sum(len(annotations[(split, filename)]) for filename in images[split])
        if total_boxes != expected["boxes"]:
            raise PackageValidationError(
                f"{split} annotation boxes={total_boxes}, expected {expected['boxes']}."
            )
        for filename, image in images[split].items():
            if len(annotations[(split, filename)]) != image["n_bbox"]:
                raise PackageValidationError(f"n_bbox mismatch for {split}/{filename}.")
    if set(class_id for class_id, class_count in counts.items() if class_count["train_manifest"]) != CLASS_IDS:
        raise PackageValidationError("Train manifest does not include all 52 classes.")
    for class_id, official in class_names.items():
        if (
            counts[class_id]["train_manifest"] != official["train_bboxes"]
            or counts[class_id]["val_manifest"] != official["val_bboxes"]
        ):
            raise PackageValidationError(
                f"Manifest bbox counts differ from official mapping for class {class_id}."
            )

    return images, annotations, class_names, counts, conversion_metadata


def parse_yolo_label(line: str, label_path: Path) -> tuple[int, list[float]]:
    fields = line.split()
    if len(fields) != 5:
        raise PackageValidationError(f"{label_path}: every label row must have exactly five fields.")
    try:
        class_id = int(fields[0])
        coords = [float(value) for value in fields[1:]]
    except ValueError as error:
        raise PackageValidationError(f"{label_path}: non-numeric YOLO row.") from error
    if class_id not in CLASS_IDS or any(not math.isfinite(value) for value in coords):
        raise PackageValidationError(f"{label_path}: invalid class ID or non-finite coordinate.")
    x_center, y_center, width, height = coords
    if (
        any(value < 0 or value > 1 for value in coords)
        or width <= 0
        or height <= 0
        or x_center - width / 2 < -1e-10
        or y_center - height / 2 < -1e-10
        or x_center + width / 2 > 1 + 1e-10
        or y_center + height / 2 > 1 + 1e-10
    ):
        raise PackageValidationError(f"{label_path}: normalized box is outside valid image bounds.")
    return class_id, coords


def verify_source_labels(
    images: dict[str, dict[str, dict[str, Any]]],
    annotations: dict[tuple[str, str], list[dict[str, Any]]],
    counts: dict[int, Counter[str]],
) -> dict[int, Counter[str]]:
    label_counts: dict[int, Counter[str]] = {class_id: Counter() for class_id in CLASS_IDS}
    for split, image_by_name in images.items():
        label_dir = YOLO_ROOT / "detection" / "labels" / split
        expected_names = {Path(filename).stem + ".txt" for filename in image_by_name}
        actual_names = {path.name for path in label_dir.glob("*.txt")}
        if actual_names != expected_names:
            raise PackageValidationError(f"{split} source image/label file names do not match.")
        for filename, image in image_by_name.items():
            label_path = label_dir / f"{Path(filename).stem}.txt"
            lines = label_path.read_text(encoding="utf-8").splitlines()
            source_boxes = annotations[(split, filename)]
            if len(lines) != len(source_boxes):
                raise PackageValidationError(f"{label_path}: row count differs from source manifest.")
            for line, source_box in zip(lines, source_boxes, strict=True):
                class_id, coords = parse_yolo_label(line, label_path)
                if class_id != source_box["class_id"]:
                    raise PackageValidationError(f"{label_path}: class ID differs from source manifest.")
                expected = (
                    (source_box["xmin"] + source_box["xmax"]) / (2 * image["width"]),
                    (source_box["ymin"] + source_box["ymax"]) / (2 * image["height"]),
                    (source_box["xmax"] - source_box["xmin"]) / image["width"],
                    (source_box["ymax"] - source_box["ymin"]) / image["height"],
                )
                if any(
                    not math.isclose(actual, target, rel_tol=1e-11, abs_tol=1e-12)
                    for actual, target in zip(coords, expected, strict=True)
                ):
                    raise PackageValidationError(f"{label_path}: normalized values differ from manifest.")
                label_counts[class_id][f"{split}_source"] += 1
                counts[class_id][f"{split}_source"] += 1
        for class_id in CLASS_IDS:
            if counts[class_id][f"{split}_manifest"] != counts[class_id][f"{split}_source"]:
                raise PackageValidationError(f"{split} source label count mismatch for class {class_id}.")
        if sum(counts[class_id][f"{split}_source"] for class_id in CLASS_IDS) != EXPECTED[split]["boxes"]:
            raise PackageValidationError(f"{split} source label total mismatch.")
    return label_counts


def write_data_yaml(path: Path, class_names: dict[int, dict[str, Any]]) -> None:
    lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        "",
        "nc: 52",
        "names:",
    ]
    lines.extend(
        f"  {class_id}: {json.dumps(class_names[class_id]['name_vi'], ensure_ascii=False)}"
        for class_id in range(52)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_dataset(
    staging_root: Path,
    images: dict[str, dict[str, dict[str, Any]]],
) -> Path:
    dataset_root = staging_root / "yolo_clean_dataset"
    for split in ("train", "val"):
        (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for filename, image in images[split].items():
            shutil.copy2(image["path"], dataset_root / "images" / split / filename)
            source_label = YOLO_ROOT / "detection" / "labels" / split / f"{Path(filename).stem}.txt"
            shutil.copy2(source_label, dataset_root / "labels" / split / source_label.name)
    class_names = load_official_classes()
    write_data_yaml(dataset_root / "data.yaml", class_names)
    return dataset_root


def verify_staging_archive(
    dataset_root: Path,
    archive_path: Path,
    images: dict[str, dict[str, dict[str, Any]]],
    annotations: dict[tuple[str, str], list[dict[str, Any]]],
    class_names: dict[int, dict[str, Any]],
) -> tuple[int, dict[int, Counter[str]]]:
    package_class_counts: dict[int, Counter[str]] = {class_id: Counter() for class_id in CLASS_IDS}
    expected_members: set[str] = {"yolo_clean_dataset/data.yaml"}
    for split in ("train", "val"):
        expected_names = set(images[split])
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if {path.name for path in image_dir.iterdir() if path.is_file()} != expected_names:
            raise PackageValidationError(f"Staging {split} image filenames differ from source.")
        if {path.name for path in label_dir.glob("*.txt")} != {
            f"{Path(name).stem}.txt" for name in expected_names
        }:
            raise PackageValidationError(f"Staging {split} label filenames differ from source.")
        for filename in expected_names:
            image_path = image_dir / filename
            label_path = label_dir / f"{Path(filename).stem}.txt"
            expected_members.add(image_path.relative_to(dataset_root.parent).as_posix())
            expected_members.add(label_path.relative_to(dataset_root.parent).as_posix())
            lines = label_path.read_text(encoding="utf-8").splitlines()
            source_boxes = annotations[(split, filename)]
            if len(lines) != len(source_boxes):
                raise PackageValidationError(f"Staging label row count mismatch: {label_path}.")
            for line, source_box in zip(lines, source_boxes, strict=True):
                class_id, _ = parse_yolo_label(line, label_path)
                if class_id != source_box["class_id"]:
                    raise PackageValidationError(f"Staging class mismatch: {label_path}.")
                package_class_counts[class_id][split] += 1

    expected_totals = {"train": 4848, "val": 805}
    for split, expected_count in expected_totals.items():
        if sum(package_class_counts[class_id][split] for class_id in CLASS_IDS) != expected_count:
            raise PackageValidationError(f"Staging {split} box total mismatch.")

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(dataset_root.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    arcname=path.relative_to(dataset_root.parent).as_posix(),
                )

    with zipfile.ZipFile(archive_path, "r") as archive:
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise PackageValidationError(f"ZIP CRC check failed for {corrupt_member}.")
        actual_members = set(archive.namelist())
        if actual_members != expected_members:
            raise PackageValidationError(
                f"ZIP member list differs from expected; missing={sorted(expected_members - actual_members)}, "
                f"extra={sorted(actual_members - expected_members)}."
            )
        packaged_names: dict[str, set[str]] = {"train": set(), "val": set()}
        archive_box_counts: Counter[str] = Counter()
        archive_class_counts: dict[int, Counter[str]] = {
            class_id: Counter() for class_id in CLASS_IDS
        }
        for member in actual_members:
            parts = Path(member).parts
            if len(parts) == 4 and parts[1] == "images":
                packaged_names[parts[2]].add(parts[3])
            elif len(parts) == 4 and parts[1] == "labels":
                split = parts[2]
                filename = Path(parts[3]).stem
                image_name = next(
                    (name for name in images[split] if Path(name).stem == filename),
                    None,
                )
                if image_name is None:
                    raise PackageValidationError(f"Unexpected archived label file: {member}")
                rows = archive.read(member).decode("utf-8").splitlines()
                if len(rows) != len(annotations[(split, image_name)]):
                    raise PackageValidationError(f"Archived annotation count mismatch: {member}")
                for line in rows:
                    class_id, _ = parse_yolo_label(line, Path(member))
                    archive_box_counts[split] += 1
                    archive_class_counts[class_id][split] += 1
        for split in ("train", "val"):
            if packaged_names[split] != set(images[split]):
                raise PackageValidationError(f"Archived {split} image names differ from source.")
            if archive_box_counts[split] != expected_totals[split]:
                raise PackageValidationError(f"Archived {split} box count mismatch.")
            for class_id in CLASS_IDS:
                if (
                    archive_class_counts[class_id][split]
                    != package_class_counts[class_id][split]
                ):
                    raise PackageValidationError(
                        f"Archived per-class count mismatch for {split}, class {class_id}."
                    )

        yaml_data = archive.read("yolo_clean_dataset/data.yaml").decode("utf-8")
        for class_id, class_name in class_names.items():
            if (
                f"{class_id}: {json.dumps(class_name['name_vi'], ensure_ascii=False)}"
                not in yaml_data
            ):
                raise PackageValidationError(f"Archived data.yaml class name mismatch for class {class_id}.")
    return archive_path.stat().st_size, package_class_counts


def write_package_report(
    status: str,
    archive_size: int | None,
    archive_hash: str | None,
    class_counts: dict[int, Counter[str]] | None,
    error: str = "",
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if status == "PASS" and class_counts is not None:
        report = [
            "# Stage 7B — Colab dataset package",
            "",
            "- **Status:** PASS",
            f"- **Created (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
            "- **Dataset:** clean_v1 images + clean_v2_yolo labels; train/validation only.",
            "- **Layout:** `yolo_clean_dataset/{images,labels}/{train,val}/` plus `data.yaml`.",
            f"- **Archive:** `{ARCHIVE_PATH.relative_to(ROOT)}`",
            f"- **Archive size:** {archive_size:,} bytes ({archive_size / (1024**2):.2f} MiB)",
            f"- **SHA-256:** `{archive_hash}`",
            "",
            "| Split | Images | Label files | Boxes |",
            "|---|---:|---:|---:|",
            "| Train | 1,839 | 1,839 | 4,848 |",
            "| Validation | 355 | 355 | 805 |",
            "| Total | 2,194 | 2,194 | 5,653 |",
            "",
            "| Class ID | Official Vietnamese name | Train boxes | Validation boxes |",
            "|---:|---|---:|---:|",
        ]
        classes = load_official_classes()
        for class_id in range(52):
            report.append(
                f"| {class_id} | {classes[class_id]['name_vi']} | "
                f"{class_counts[class_id]['train']} | {class_counts[class_id]['val']} |"
            )
        report += [
            "",
            "Archive CRC, member list, all image/label pairs, normalized YOLO rows, "
            "class IDs/names and per-class counts were verified after packaging.",
            "Original test and unknown data were not included or accessed.",
            "",
        ]
    else:
        report = [
            "# Stage 7B — Colab dataset package",
            "",
            f"- **Status:** {status}",
            f"- **Time (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
            f"- **Error:** {error}",
            "- No source dataset files were modified.",
            "",
        ]
    PACKAGE_REPORT.write_text("\n".join(report), encoding="utf-8")


def package_dataset() -> None:
    if PACKAGE_DIR.exists() or ARCHIVE_PATH.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing dataset package. Move/archive the "
            "previous output explicitly before rerunning."
        )
    staging_root: Path | None = None
    final_directory_published = False
    try:
        images, annotations, class_names, class_counts, _ = validate_source()
        verify_source_labels(images, annotations, class_counts)
        staging_root = Path(tempfile.mkdtemp(
            prefix=".yolo_clean_dataset_staging_",
            dir=str(PACKAGE_DIR.parent),
        ))
        staged_dataset = copy_dataset(staging_root, images)
        staged_archive = staging_root / "yolo_clean_dataset.zip"
        size, verified_counts = verify_staging_archive(
            staged_dataset, staged_archive, images, annotations, class_names
        )
        archive_digest = sha256_file(staged_archive)
        if PACKAGE_DIR.exists() or ARCHIVE_PATH.exists():
            raise FileExistsError("Package destination appeared during staging; refusing publication.")
        os.replace(staged_dataset, PACKAGE_DIR)
        final_directory_published = True
        os.replace(staged_archive, ARCHIVE_PATH)
        write_package_report("PASS", size, archive_digest, verified_counts)
        print(f"Dataset package created: {PACKAGE_DIR}")
        print(f"ZIP archive: {ARCHIVE_PATH}")
        print(f"Archive size: {size:,} bytes; SHA-256: {archive_digest}")
    except Exception as error:
        write_package_report(
            "FAILED",
            None,
            None,
            None,
            f"{type(error).__name__}: {error}",
        )
        if final_directory_published:
            print(
                f"WARNING: package directory was published but ZIP/reporting failed; "
                f"it has been preserved at {PACKAGE_DIR}.",
            )
        raise
    finally:
        if staging_root is not None and staging_root.exists():
            shutil.rmtree(staging_root)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify and package the clean_v1 YOLO dataset for Google Colab."
    )
    parser.add_argument(
        "--confirm-package",
        action="store_true",
        help="Required acknowledgement before creating a new dataset copy and ZIP.",
    )
    args = parser.parse_args()
    if not args.confirm_package:
        parser.error("Pass --confirm-package to create the Colab dataset package.")
    package_dataset()


if __name__ == "__main__":
    main()

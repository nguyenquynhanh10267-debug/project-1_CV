"""Chạy toàn bộ pipeline Stage 2 và kiểm tra đầu ra bắt buộc."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from config import OUT_DIR, RAW_DIR, setup_logging

LOGGER = setup_logging("run_all")
STAGE_DIR = Path(__file__).resolve().parent
PIPELINE = [
    "01_clean_and_group.py",
    "02_split.py",
    "03_build_detection.py",
    "04_build_classification.py",
    "05_augment_classification.py",
    "06_ablation_preprocess.py",
    "07_report.py",
]


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy tuần tự pipeline tiền xử lý Stage 2.")
    parser.add_argument("--force", action="store_true", help="Cho phép ghi đè artifact Stage 2.")
    parser.add_argument("--hsv_hist", action="store_true", help="Ghép histogram HSV vào HOG.")
    parser.add_argument("--skip-ablation", action="store_true", help="Bỏ qua thực nghiệm ablation.")
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> None:
    scripts = [script for script in PIPELINE if not (args.skip_ablation and script.startswith("06_"))]
    for script in scripts:
        command = [sys.executable, str(STAGE_DIR / script)]
        if args.force:
            command.append("--force")
        if args.hsv_hist and script == "04_build_classification.py":
            command.append("--hsv_hist")
        LOGGER.info("Chạy stage: %s", script)
        subprocess.run(command, cwd=STAGE_DIR.parent, check=True)


def validate_outputs() -> None:
    manifest_path = OUT_DIR / "split_manifest.csv"
    groups_path = OUT_DIR / "image_groups.csv"
    fixed_path = OUT_DIR / "annotations_fixed.csv"
    crops_path = OUT_DIR / "classification_manifest.csv"
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    annotations = pd.read_csv(fixed_path, encoding="utf-8-sig")
    groups = pd.read_csv(groups_path, encoding="utf-8-sig")
    crops = pd.read_csv(crops_path, encoding="utf-8-sig")

    merged_groups = manifest.groupby("group_id")["split"].nunique()
    assert not merged_groups.gt(1).any(), "Group bị tách qua nhiều split."
    print("✓ Group không bị tách qua nhiều split.")

    expected_boxes = len(annotations)
    written_boxes = 0
    expected_images = manifest["filename"].nunique()
    actual_images = 0
    invalid_coordinates = []
    detection_root = OUT_DIR / "detection"
    for row in manifest.itertuples(index=False):
        image_path = detection_root / "images" / row.split / row.filename
        label_path = detection_root / "labels" / row.split / f"{Path(row.filename).stem}.txt"
        assert image_path.is_file(), f"Thiếu ảnh detection: {image_path}"
        assert label_path.is_file(), f"Thiếu label detection: {label_path}"
        actual_images += 1
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            values = line.split()
            assert len(values) == 5, f"Label YOLO sai format: {label_path}:{line_number}"
            class_id = int(values[0])
            coordinates = [float(value) for value in values[1:]]
            if class_id < 0 or class_id >= 52 or any(value < 0 or value > 1 for value in coordinates):
                invalid_coordinates.append(f"{label_path}:{line_number}")
            written_boxes += 1
    assert actual_images == expected_images
    assert written_boxes == expected_boxes, (
        f"Detection ghi {written_boxes} bbox, annotations_fixed có {expected_boxes}."
    )
    assert not invalid_coordinates, f"Tọa độ YOLO lỗi: {invalid_coordinates[:3]}"
    print(f"✓ Detection: {actual_images:,} ảnh, {written_boxes:,} bbox; tọa độ trong [0,1].")

    disk_crops = sum(
        1 for size_dir in (OUT_DIR / "classification").iterdir()
        if size_dir.is_dir() and size_dir.name.isdigit()
        for path in size_dir.rglob("*.png")
    )
    assert len(crops) == disk_crops, (
        f"Manifest classification có {len(crops)} crop, tìm thấy {disk_crops} PNG."
    )
    print(f"✓ Classification: manifest khớp {disk_crops:,} PNG.")

    augmented_root = OUT_DIR / "classification_aug"
    validation_augments = [
        path for split in ("val", "test")
        for path in augmented_root.rglob(f"{split}/*")
        if path.is_file()
    ] if augmented_root.exists() else []
    assert not validation_augments, (
        f"Val/test có file augmentation: {validation_augments[:3]}"
    )
    print("✓ Không có ảnh augmentation trong val/test.")
    print("✓ Hoàn tất các kiểm tra bắt buộc Stage 2.")


def main() -> None:
    args = parse_cli()
    if not (RAW_DIR / "images").is_dir():
        raise FileNotFoundError(f"Không tìm thấy ảnh nguồn: {RAW_DIR / 'images'}")
    run_pipeline(args)
    validate_outputs()


if __name__ == "__main__":
    main()

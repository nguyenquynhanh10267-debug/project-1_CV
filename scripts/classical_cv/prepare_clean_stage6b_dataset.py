"""Prepare a provenance-clean, versioned Stage 6B dataset without model execution."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SPLIT_MANIFEST = ROOT / "data" / "processed" / "metadata" / "split_manifest.csv"
ANNOTATIONS = ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv"
CLASS_MAPPING = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
CROP_MANIFEST = ROOT / "reports" / "preprocessing" / "tables" / "classification_manifest.csv"
ORIGINAL_SPLITS = ROOT / "data" / "raw" / "vietnam_traffic_sign" / "split_dataset"
SOURCE_IMAGES = ROOT / "data" / "processed" / "detection" / "images"
SOURCE_CROPS = ROOT / "data" / "processed" / "classification" / "64"
OUTPUT_ROOT = ROOT / "data" / "processed" / "clean_v1"
REPORT = ROOT / "reports" / "stage6b" / "clean_reset_plan.md"
EXPECTED_IMAGES = {"train": 1839, "val": 355}
EXPECTED_CROPS = {"train": 4755, "val": 802}
SPLITS = ("train", "val")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_split_list(path: Path) -> set[str]:
    return {
        PureWindowsPath(line.strip().replace("/", "\\")).name
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    }


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def require_fields(rows: list[dict[str, str]], required: set[str], label: str) -> None:
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{label} thiếu cột: {sorted(required - set(rows[0] if rows else []))}")


def main() -> None:
    required_paths = (
        SPLIT_MANIFEST,
        ANNOTATIONS,
        CLASS_MAPPING,
        CROP_MANIFEST,
        ORIGINAL_SPLITS / "train_files.txt",
        ORIGINAL_SPLITS / "test_files.txt",
        SOURCE_IMAGES / "train",
        SOURCE_IMAGES / "val",
        SOURCE_CROPS / "train",
        SOURCE_CROPS / "val",
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Thiếu nguồn dữ liệu:\n" + "\n".join(missing))
    if OUTPUT_ROOT.exists() or REPORT.exists():
        raise FileExistsError(
            "Không ghi đè clean dataset/report đã tồn tại: "
            + ", ".join(str(path) for path in (OUTPUT_ROOT, REPORT) if path.exists())
        )

    original_train = read_split_list(ORIGINAL_SPLITS / "train_files.txt")
    original_test = read_split_list(ORIGINAL_SPLITS / "test_files.txt")
    if original_train & original_test:
        raise ValueError("Danh sách split gốc train/test bị giao nhau.")

    split_rows = read_csv(SPLIT_MANIFEST)
    require_fields(
        split_rows,
        {"filename", "group_id", "split", "n_bbox", "split_original"},
        "split_manifest.csv",
    )
    if len({row["filename"] for row in split_rows}) != len(split_rows):
        raise ValueError("split_manifest.csv có filename lặp.")
    split_by_name = {row["filename"]: row for row in split_rows}
    selected_images: dict[str, list[dict[str, str]]] = {
        split: [
            row for row in split_rows
            if row["split"] == split
            and row["split_original"] == "train"
            and row["filename"] in original_train
        ]
        for split in SPLITS
    }
    for split in SPLITS:
        if len(selected_images[split]) != EXPECTED_IMAGES[split]:
            raise ValueError(
                f"{split}: số ảnh provenance train không khớp "
                f"{len(selected_images[split])} != {EXPECTED_IMAGES[split]}."
            )
    selected_names = {
        split: {row["filename"] for row in selected_images[split]}
        for split in SPLITS
    }
    all_selected_names = set.union(*selected_names.values())
    if all_selected_names & original_test:
        raise ValueError("Allowlist chứa filename thuộc test_files.txt.")
    if any(row["split_original"] != "train" for rows in selected_images.values() for row in rows):
        raise ValueError("Allowlist có provenance unknown hoặc không phải train gốc.")
    train_groups = {row["group_id"] for row in selected_images["train"]}
    val_groups = {row["group_id"] for row in selected_images["val"]}
    if train_groups & val_groups:
        raise ValueError("Group leakage giữa train và validation sạch.")

    mapping_rows = read_csv(CLASS_MAPPING)
    require_fields(mapping_rows, {"class_id", "name_vi", "name_en"}, "class_mapping.csv")
    mapping: dict[int, dict[str, str]] = {}
    for row in mapping_rows:
        class_id = int(row["class_id"])
        if class_id in mapping or not 0 <= class_id < 52:
            raise ValueError("Class mapping có ID trùng hoặc ngoài phạm vi 0..51.")
        mapping[class_id] = row
    if set(mapping) != set(range(52)):
        raise ValueError("Class mapping không có đủ 52 lớp ID 0..51.")

    annotations_all = read_csv(ANNOTATIONS)
    require_fields(
        annotations_all,
        {"filename", "class_id", "class_name", "xmin", "ymin", "xmax", "ymax",
         "img_w", "img_h", "bbox_w", "bbox_h", "is_tiny", "split_original"},
        "annotations_fixed.csv",
    )
    annotations: list[dict[str, Any]] = []
    annotation_counts: Counter[str] = Counter()
    bbox_counts: Counter[tuple[str, int]] = Counter()
    for row in annotations_all:
        filename = row["filename"]
        if filename not in all_selected_names:
            continue
        if row["split_original"] != "train":
            raise ValueError(f"Annotation provenance không khớp allowlist: {filename}")
        source_split = split_by_name[filename]["split"]
        class_id = int(row["class_id"])
        if class_id not in mapping:
            raise ValueError(f"Annotation class ID không hợp lệ: {class_id}")
        annotation_counts[filename] += 1
        bbox_counts[(source_split, class_id)] += 1
        annotations.append({
            "filename": filename,
            "split": source_split,
            "group_id": split_by_name[filename]["group_id"],
            "image_path": f"detection/images/{source_split}/{filename}",
            "class_id": class_id,
            "class_name": mapping[class_id]["name_en"],
            "xmin": row["xmin"],
            "ymin": row["ymin"],
            "xmax": row["xmax"],
            "ymax": row["ymax"],
            "img_w": row["img_w"],
            "img_h": row["img_h"],
            "bbox_w": row["bbox_w"],
            "bbox_h": row["bbox_h"],
            "is_tiny": row["is_tiny"],
        })
    for split in SPLITS:
        expected_bbox_count = sum(int(row["n_bbox"]) for row in selected_images[split])
        actual_bbox_count = sum(
            annotation_counts[name] for name in selected_names[split]
        )
        if actual_bbox_count != expected_bbox_count:
            raise ValueError(
                f"{split}: annotation count lệch split manifest "
                f"{actual_bbox_count} != {expected_bbox_count}."
            )
        for row in selected_images[split]:
            if annotation_counts[row["filename"]] != int(row["n_bbox"]):
                raise ValueError(
                    f"{row['filename']}: bbox count lệch image manifest "
                    f"{annotation_counts[row['filename']]} != {row['n_bbox']}."
                )

    crop_rows_all = read_csv(CROP_MANIFEST)
    require_fields(
        crop_rows_all,
        {"crop_path", "split", "class_id", "source_image", "group_id",
         "bbox", "orig_w", "orig_h", "crop_w", "crop_h", "was_upscaled"},
        "classification_manifest.csv",
    )
    crop_rows = {
        split: [
            row for row in crop_rows_all
            if row["split"] == split
            and "/classification/64/" in row["crop_path"].replace("\\", "/").casefold()
            and PureWindowsPath(row["source_image"]).name in selected_names[split]
        ]
        for split in SPLITS
    }
    crop_lookup: dict[tuple[str, int, str], Path] = {}
    for split in SPLITS:
        for class_dir in (SOURCE_CROPS / split).iterdir():
            if not class_dir.is_dir():
                continue
            try:
                class_id = int(class_dir.name)
            except ValueError as exc:
                raise ValueError(f"Thư mục class crop không hợp lệ: {class_dir}") from exc
            for path in class_dir.iterdir():
                if path.is_file():
                    key = (split, class_id, path.name.casefold())
                    if key in crop_lookup:
                        raise ValueError(f"Crop file collision: {key}")
                    crop_lookup[key] = path
    for split in SPLITS:
        if len(crop_rows[split]) != EXPECTED_CROPS[split]:
            raise ValueError(
                f"{split}: số crop sạch không khớp "
                f"{len(crop_rows[split])} != {EXPECTED_CROPS[split]}."
            )
        classes = {int(row["class_id"]) for row in crop_rows[split]}
        if split == "train" and classes != set(range(52)):
            raise ValueError("Train crops sạch phải bao phủ đủ 52 class ID.")
        crop_names = [
            (
                split,
                int(row["class_id"]),
                PureWindowsPath(row["crop_path"]).name.casefold(),
            )
            for row in crop_rows[split]
        ]
        if len(crop_names) != len(set(crop_names)):
            raise ValueError(f"{split}: crop manifest có entry trùng.")
        for row, key in zip(crop_rows[split], crop_names, strict=True):
            source_name = PureWindowsPath(row["source_image"]).name
            if source_name not in selected_names[split]:
                raise ValueError(f"Crop trỏ đến ảnh ngoài allowlist: {source_name}")
            if key not in crop_lookup:
                raise FileNotFoundError(f"Thiếu crop source đã manifest: {key}")
            if int(row["class_id"]) not in mapping:
                raise ValueError(f"Crop class ID không hợp lệ: {row['class_id']}")

    image_sources: dict[tuple[str, str], Path] = {}
    for split in SPLITS:
        for row in selected_images[split]:
            path = SOURCE_IMAGES / split / row["filename"]
            if not path.is_file():
                raise FileNotFoundError(f"Thiếu ảnh detection sạch: {path}")
            image_sources[(split, row["filename"])] = path

    image_integrity: list[dict[str, Any]] = []
    crop_integrity: list[dict[str, Any]] = []
    exact_image_groups: defaultdict[str, list[str]] = defaultdict(list)
    exact_crop_groups: defaultdict[str, list[str]] = defaultdict(list)
    image_dims: dict[tuple[str, str], tuple[int, int]] = {}

    for (split, filename), source in tqdm(
        image_sources.items(), desc="Audit ảnh detection allowlist"
    ):
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise OSError(f"Ảnh detection hỏng/không đọc được: {source}")
        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError(f"Kích thước ảnh detection không hợp lệ: {source}")
        source_record = split_by_name[filename]
        if int(source_record["n_bbox"]) != annotation_counts[filename]:
            raise ValueError(f"{filename}: bbox count không khớp annotation.")
        for box in (
            row for row in annotations if row["filename"] == filename
        ):
            if int(box["img_w"]) != width or int(box["img_h"]) != height:
                raise ValueError(f"{filename}: annotation image size không khớp ảnh.")
            xmin, ymin = float(box["xmin"]), float(box["ymin"])
            xmax, ymax = float(box["xmax"]), float(box["ymax"])
            if (
                xmax <= xmin or ymax <= ymin
                or xmin < -1e-4 or ymin < -1e-4
                or xmax > width + 1e-4 or ymax > height + 1e-4
            ):
                raise ValueError(f"{filename}: bbox ngoài ảnh hoặc không hợp lệ.")
        digest = md5_file(source)
        exact_image_groups[digest].append(f"{split}/{filename}")
        image_dims[(split, filename)] = (width, height)
        image_integrity.append({
            "file_type": "detection_image",
            "split": split,
            "relative_path": f"detection/images/{split}/{filename}",
            "source_image": filename,
            "class_id": "",
            "width": width,
            "height": height,
            "bytes": source.stat().st_size,
            "md5": digest,
        })

    for split in SPLITS:
        for row in tqdm(crop_rows[split], desc=f"Audit crop {split}"):
            class_id = int(row["class_id"])
            filename = PureWindowsPath(row["crop_path"]).name
            source = crop_lookup[(split, class_id, filename.casefold())]
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None or image.shape != (64, 64, 3):
                raise OSError(f"Crop hỏng hoặc không phải 64×64×3: {source}")
            digest = md5_file(source)
            relative_path = (
                f"classification/64/{split}/{class_id:02d}/{filename}"
            )
            exact_crop_groups[digest].append(relative_path)
            crop_integrity.append({
                "file_type": "classification_crop",
                "split": split,
                "relative_path": relative_path,
                "source_image": PureWindowsPath(row["source_image"]).name,
                "class_id": class_id,
                "width": 64,
                "height": 64,
                "bytes": source.stat().st_size,
                "md5": digest,
            })

    output_image_rows: list[dict[str, Any]] = []
    class_counts = {
        (split, class_id): {
            "bboxes": bbox_counts[(split, class_id)],
            "crops": sum(
                int(row["class_id"]) == class_id for row in crop_rows[split]
            ),
        }
        for split in SPLITS for class_id in range(52)
    }
    for split in SPLITS:
        for row in selected_images[split]:
            width, height = image_dims[(split, row["filename"])]
            output_image_rows.append({
                "filename": row["filename"],
                "split": split,
                "split_original": "train",
                "group_id": row["group_id"],
                "n_bbox": annotation_counts[row["filename"]],
                "width": width,
                "height": height,
                "image_path": f"detection/images/{split}/{row['filename']}",
            })

    output_crop_rows = []
    for split in SPLITS:
        for row in crop_rows[split]:
            class_id = int(row["class_id"])
            filename = PureWindowsPath(row["crop_path"]).name
            output_crop_rows.append({
                **row,
                "crop_path": (
                    f"classification/64/{split}/{class_id:02d}/{filename}"
                ),
                "source_image": PureWindowsPath(row["source_image"]).name,
            })
    class_output_rows = []
    for class_id in range(52):
        class_output_rows.append({
            "class_id": class_id,
            "name_vi": mapping[class_id]["name_vi"],
            "name_en": mapping[class_id]["name_en"],
            "train_bboxes": bbox_counts[("train", class_id)],
            "val_bboxes": bbox_counts[("val", class_id)],
            "train_crops": class_counts[("train", class_id)]["crops"],
            "val_crops": class_counts[("val", class_id)]["crops"],
        })
    train_crop_counts = [
        class_counts[("train", class_id)]["crops"] for class_id in range(52)
    ]
    val_crop_counts = [
        class_counts[("val", class_id)]["crops"] for class_id in range(52)
    ]
    val_missing_crop_classes = [
        class_id for class_id, count in enumerate(val_crop_counts) if count == 0
    ]

    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Dataset output xuất hiện trong lúc audit: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True)
    for split in SPLITS:
        (OUTPUT_ROOT / "detection" / "images" / split).mkdir(parents=True)
        (OUTPUT_ROOT / "classification" / "64" / split).mkdir(parents=True)

    image_hashes = {
        row["relative_path"]: row["md5"] for row in image_integrity
    }
    crop_hashes = {
        row["relative_path"]: row["md5"] for row in crop_integrity
    }
    for row in tqdm(output_image_rows, desc="Copy ảnh detection sạch"):
        source = image_sources[(row["split"], row["filename"])]
        target = OUTPUT_ROOT / row["image_path"]
        shutil.copy2(source, target)
        if md5_file(target) != image_hashes[row["image_path"]]:
            raise IOError(f"Hash ảnh khác sau khi copy: {target}")
    for split in SPLITS:
        for row in tqdm(crop_rows[split], desc=f"Copy crop sạch {split}"):
            class_id = int(row["class_id"])
            filename = PureWindowsPath(row["crop_path"]).name
            source = crop_lookup[(split, class_id, filename.casefold())]
            target = OUTPUT_ROOT / "classification" / "64" / split / f"{class_id:02d}" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            relative_path = f"classification/64/{split}/{class_id:02d}/{filename}"
            expected_hash = crop_hashes[relative_path]
            if md5_file(target) != expected_hash:
                raise IOError(f"Hash crop khác sau khi copy: {target}")

    metadata_dir = OUTPUT_ROOT / "metadata"
    metadata_dir.mkdir()
    annotation_fields = [
        "filename", "split", "group_id", "image_path", "class_id", "class_name",
        "xmin", "ymin", "xmax", "ymax", "img_w", "img_h", "bbox_w", "bbox_h",
        "is_tiny",
    ]
    image_fields = [
        "filename", "split", "split_original", "group_id", "n_bbox",
        "width", "height", "image_path",
    ]
    crop_fields = [
        "crop_path", "split", "class_id", "source_image", "group_id", "bbox",
        "orig_w", "orig_h", "crop_w", "crop_h", "was_upscaled",
    ]
    class_fields = [
        "class_id", "name_vi", "name_en", "train_bboxes", "val_bboxes",
        "train_crops", "val_crops",
    ]
    write_csv(metadata_dir / "detection_manifest.csv", annotations, annotation_fields)
    write_csv(metadata_dir / "image_manifest.csv", output_image_rows, image_fields)
    write_csv(metadata_dir / "classification_manifest.csv", output_crop_rows, crop_fields)
    write_csv(metadata_dir / "class_mapping.csv", class_output_rows, class_fields)
    write_csv(
        metadata_dir / "file_integrity.csv",
        image_integrity + crop_integrity,
        ["file_type", "split", "relative_path", "source_image", "class_id",
         "width", "height", "bytes", "md5"],
    )

    metadata = {
        "dataset_version": "clean_v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_original_split": "train",
        "included_current_splits": list(SPLITS),
        "excluded_original_test_filenames": len(original_test),
        "excluded_unknown_current_split_images": sum(
            row["split_original"] == "unknown" and row["split"] in SPLITS
            for row in split_rows
        ),
        "excluded_original_train_images_in_current_test_split": sum(
            row["split"] == "test" and row["split_original"] == "train"
            for row in split_rows
        ),
        "counts": {
            split: {
                "images": len(selected_images[split]),
                "bounding_boxes": sum(
                    annotation_counts[name] for name in selected_names[split]
                ),
                "classification_crops_64": len(crop_rows[split]),
                "classes_with_crops": len({
                    int(row["class_id"]) for row in crop_rows[split]
                }),
            }
            for split in SPLITS
        },
        "class_ids": list(range(52)),
        "class_coverage": {
            "train_classes_with_crops": sum(count > 0 for count in train_crop_counts),
            "val_classes_with_crops": sum(count > 0 for count in val_crop_counts),
            "val_classes_without_crops": val_missing_crop_classes,
        },
        "train_crop_imbalance": {
            "minimum_per_class": min(train_crop_counts),
            "minimum_class_ids": [
                i for i, count in enumerate(train_crop_counts)
                if count == min(train_crop_counts)
            ],
            "maximum_per_class": max(train_crop_counts),
            "maximum_class_ids": [
                i for i, count in enumerate(train_crop_counts)
                if count == max(train_crop_counts)
            ],
            "max_to_min_ratio": max(train_crop_counts) / min(train_crop_counts),
            "classes_below_10": sum(count < 10 for count in train_crop_counts),
            "classes_below_30": sum(count < 30 for count in train_crop_counts),
            "classes_below_50": sum(count < 50 for count in train_crop_counts),
        },
        "group_intersection_train_val": 0,
        "test_accessed": False,
        "training_performed": False,
        "inference_performed": False,
        "hpo_performed": False,
        "duplicate_audit": {
            "method": "MD5 over allowlisted detection images and 64x64 crops only",
            "detection_image_duplicate_groups": sum(
                len(paths) > 1 for paths in exact_image_groups.values()
            ),
            "crop_duplicate_groups": sum(
                len(paths) > 1 for paths in exact_crop_groups.values()
            ),
            "pHash_recomputed": False,
        },
    }
    (metadata_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    all_integrity = image_integrity + crop_integrity
    report_lines = [
        "# Stage 6B — Clean data reset & reproducible pipeline",
        "",
        "## Dataset sạch được chuẩn bị",
        "",
        f"- Bản dữ liệu mới: `{OUTPUT_ROOT.relative_to(ROOT)}`.",
        "- Chỉ gồm filename thuộc `train_files.txt` và các split hiện tại train/val; không đọc nội dung ảnh test.",
        "- Loại toàn bộ filename `test_files.txt`, provenance unknown và ảnh train gốc hiện nằm trong split test mới.",
        f"- Train: **{metadata['counts']['train']['images']} ảnh / {metadata['counts']['train']['bounding_boxes']} bbox / {metadata['counts']['train']['classification_crops_64']} crop**.",
        f"- Validation: **{metadata['counts']['val']['images']} ảnh / {metadata['counts']['val']['bounding_boxes']} bbox / {metadata['counts']['val']['classification_crops_64']} crop**.",
        "- 52 class ID giữ nguyên; train crop chứa đủ 52 lớp. Group train/validation disjoint.",
        f"- Validation crop bao phủ **{metadata['class_coverage']['val_classes_with_crops']}/52 lớp**; không có crop lớp ID {', '.join(map(str, val_missing_crop_classes))}. Train crop imbalance max/min={metadata['train_crop_imbalance']['max_to_min_ratio']:.2f} ({metadata['train_crop_imbalance']['minimum_per_class']}–{metadata['train_crop_imbalance']['maximum_per_class']}).",
        "- Detection manifest được đối chiếu bbox count từng ảnh, kích thước ảnh và biên bbox; bbox không hợp lệ: 0.",
        f"- MD5 duplicate groups: images={metadata['duplicate_audit']['detection_image_duplicate_groups']}, crops={metadata['duplicate_audit']['crop_duplicate_groups']}.",
        f"- Ảnh/crop được kiểm tra decode và integrity: {len(all_integrity):,}; file thiếu/corrupt: 0.",
        "- Không chạy training, inference hoặc HPO.",
        "",
        "## Audit thành phần cũ",
        "",
        "| Thành phần | Bằng chứng provenance | Quyết định |",
        "|---|---|---|",
        "| Candidate generator code (`src/image_processing.py`) | Thuật toán HSV-mask/contour/geometry/NMS là code deterministic, không có state học được | Có thể tái sử dụng implementation; kiểm tra lại tham số trên clean validation |",
        "| HSV thresholds (`models/classical_cv/pilot/hsv_thresholds.yaml`) | YAML ghi `source_split=train`, `source_images=70`, nhưng không lưu danh sách 70 filename để xác nhận provenance | Không chấp nhận làm cấu hình chính thức; tạo/tái chọn từ clean train và chỉ đánh giá bằng clean validation |",
        "| Candidate SVM Stage 4 (`models/classical_cv/flatten_v2/pilot/candidate_svm.joblib`) | `candidate_training_samples.csv`: 988 training records; 251 record có nguồn original-test, gồm foreground/background records | Không tái sử dụng model/scaler/PCA/config đã fit; huấn luyện background gate mới từ clean train |",
        "| Flatten + SVM Stage 6B (`models/stage6b/svm_selected_model.joblib`) | Cũ fit trên 5.903 crop, trong đó 1.148 từ original-test; 203/1.005 validation crop cũng từ original-test | Không tái sử dụng model/HPO/evaluation; chạy lại từ đầu trên clean manifests |",
        "| Preprocessing RGB 32×32 (`src/traditional_ml/preprocessing.py`) | Deterministic resize/convert/flatten/scaling; không có scaler/PCA học từ data | Có thể tái sử dụng code và cấu hình làm baseline, sau khi kiểm thử trên clean bundle |",
        "| Class mapping (`data/processed/metadata/class_mapping.csv`) | Class ID 0–51 và tên lớp là taxonomy ổn định; các count trong mapping cũ phụ thuộc split nhiễm | Giữ ID/name; đã tạo lại counts cho 52 lớp trong clean dataset |",
        "| Candidate generator geometric config | Không phải model learned, nhưng các lựa chọn Stage 4/5 dùng validation có nguồn test gốc | Chỉ giữ code/giá trị làm điểm khởi đầu; xác nhận lại trên clean train/validation |",
        "",
        "Stage 4 candidate classifier cũ không được dùng làm background gate. Candidate SVM cũ có 251/988 record từ ảnh test gốc. Threshold YAML không có filename đủ để chứng minh độc lập với test.",
        "",
        "## Cấu trúc và artifact phiên bản mới",
        "",
        "- Dataset: `data/processed/clean_v1/` (`detection/images/{train,val}`, `classification/64/{train,val}`, `metadata/`).",
        "- Manifests: `metadata/image_manifest.csv`, `metadata/detection_manifest.csv`, `metadata/classification_manifest.csv`, `metadata/class_mapping.csv`, `metadata/file_integrity.csv`, `metadata/dataset_metadata.json`.",
        "- Model mới đề xuất: `models/classical_cv/clean_v1/candidate_gate/` và `models/stage6b/clean_v2/`; không ghi đè model pilot hoặc Stage 6B cũ.",
        "- Báo cáo mới đề xuất: `reports/stage6b/clean_v1/`; báo cáo hiện tại `reports/stage6b/` giữ nguyên và được xem là contaminated by original-test provenance.",
        "",
        "## Thứ tự thực hiện đề xuất sau xác nhận",
        "",
        "1. Chốt `clean_v1` manifests; audit class imbalance, bbox policy, crop integrity và hash/duplicate policy.",
        "2. Đánh giá candidate-generator baseline trên clean train/validation; giữ thuật toán, chỉ thay đổi tham số nếu có bằng chứng validation sạch.",
        "3. Sinh foreground/background candidate samples chỉ từ clean train; định nghĩa vùng ambiguous/negative trước khi fit.",
        "4. Huấn luyện background gate mới và lưu riêng trong `models/classical_cv/clean_v1/candidate_gate/`.",
        "5. Huấn luyện Flatten + SVM từ 4.755 train crops sạch; HPO trên 802 validation crops, không dùng validation để fit preprocessing.",
        "6. Chạy classification evaluation; khóa cấu hình/model trước khi E2E.",
        "7. Đánh giá end-to-end trên clean validation với evaluator cố định, sau xác nhận riêng.",
        "",
        "## Rủi ro và giới hạn còn lại",
        "",
        "- Validation sạch chỉ có 355 ảnh và 802 crop; class coverage/mất cân bằng cần được xem xét trước khi HPO.",
        "- 358 ảnh original-train hiện ở split test mới bị loại theo yêu cầu; chúng không được kéo vào clean train/validation.",
        "- 16 ảnh unknown trong current train và 6 trong current val bị loại. Nguồn gốc 25 unknown toàn manifest chưa được giải quyết.",
        "- HSV YAML không lưu danh sách source filename; provenance của từng mẫu pixel không thể khôi phục từ artifact hiện tại.",
        "- MD5 duplicate được tính lại trên clean images/crops; pHash không tính lại. Group metadata train/val đang disjoint.",
        "- Chưa xác minh lại completeness/đúng nhãn trên pixel toàn bộ ảnh; giữ nguyên annotations đã audit, không tự sửa nhãn.",
        "- Toàn bộ model, HPO, pilot metrics và Stage 4/5/6 reports cũ cần được giữ lại nhưng không dùng làm kết quả test-independent.",
        "",
        "## Xác nhận phạm vi",
        "",
        "- `test_accessed=false`; không mở ảnh test, không train, không inference, không HPO.",
        "- Dataset mới chỉ dùng các file được allowlist bằng original-train filenames; mọi file nguồn hiện tại được giữ nguyên.",
        "- Bằng chứng provenance/model: `data/processed/metadata/split_manifest.csv`, `data/raw/vietnam_traffic_sign/split_dataset/{train_files.txt,test_files.txt}`, `reports/preprocessing/tables/classification_manifest.csv`, `data/interim/classical_cv/flatten_v2/pilot/candidate_training_samples.csv`, `data/processed/flatten_v2/pilot/selected_source_images.csv`, và metadata model/config hiện hành.",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "dataset_root": str(OUTPUT_ROOT),
        "report": str(REPORT),
        "counts": metadata["counts"],
        "integrity_rows": len(all_integrity),
        "image_duplicate_groups": metadata["duplicate_audit"]["detection_image_duplicate_groups"],
        "crop_duplicate_groups": metadata["duplicate_audit"]["crop_duplicate_groups"],
        "test_accessed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Train and evaluate the clean_v1 52-class RGB Flatten + RBF SVM baseline."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.svm import SVC
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Nạp package trước các module con để tránh vòng import sẵn có giữa detector và image_processing.
import traditional_ml  # noqa: F401
from traditional_ml.clean_v1_classifier import load_model, predict as predict_crop
from traditional_ml.preprocessing import preprocess_for_svm


DATASET = ROOT / "data" / "processed" / "clean_v1"
CLASSIFICATION_ROOT = DATASET / "classification" / "64"
METADATA_ROOT = DATASET / "metadata"
IMAGE_MANIFEST = METADATA_ROOT / "classification_manifest.csv"
INTEGRITY_MANIFEST = METADATA_ROOT / "file_integrity.csv"
CLASS_MAPPING_FILE = METADATA_ROOT / "class_mapping.csv"
DATASET_METADATA_FILE = METADATA_ROOT / "dataset_metadata.json"
MODEL_DIR = ROOT / "models" / "classical_cv" / "clean_v1" / "classifier_svm"
REPORT_DIR = ROOT / "reports" / "stage6b" / "clean_v1" / "classifier_svm"

EXPECTED_COUNTS = {"train": 4755, "val": 802}
CLASS_IDS = set(range(52))
MODEL_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "class_weight": None,
    "probability": False,
    "decision_function_shape": "ovr",
    "cache_size_mb": 512,
    "random_state": 42,
}
PREPROCESSING_CONFIG = {
    "name": "rgb_32_flatten",
    "size": 32,
    "mode": "rgb",
    "blur": False,
    "clahe": False,
    "input_color_order": "BGR",
    "color_space": "RGB",
    "resize_method": "INTER_AREA",
    "flatten": True,
    "flatten_order": "C",
    "feature_dtype": "float32",
    "feature_normalization": "divide_by_255_to_0_1",
    "pca": False,
}

matplotlib.use("Agg")
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV không có header: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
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


def audit_dataset() -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[int, dict[str, Any]],
    dict[str, Any],
]:
    required = (
        IMAGE_MANIFEST,
        INTEGRITY_MANIFEST,
        CLASS_MAPPING_FILE,
        DATASET_METADATA_FILE,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu metadata clean_v1:\n" + "\n".join(missing))

    metadata = json.loads(DATASET_METADATA_FILE.read_text(encoding="utf-8"))
    if metadata.get("dataset_version") != "clean_v1":
        raise ValueError("Chỉ chấp nhận dataset_version=clean_v1.")
    if metadata.get("test_accessed") is not False:
        raise ValueError("Metadata không xác nhận test chưa được truy cập.")
    expected_metadata_counts = {
        split: EXPECTED_COUNTS[split]
        for split in EXPECTED_COUNTS
    }
    for split, expected in expected_metadata_counts.items():
        actual = metadata.get("counts", {}).get(split, {}).get("classification_crops_64")
        if actual != expected:
            raise ValueError(
                f"Metadata crop count {split}={actual}, kỳ vọng {expected}."
            )

    mapping_rows = read_csv(CLASS_MAPPING_FILE)
    mapping: dict[int, dict[str, Any]] = {}
    for row in mapping_rows:
        class_id = int(row["class_id"])
        if class_id in mapping:
            raise ValueError(f"class_id bị lặp trong mapping: {class_id}")
        if not row.get("name_vi") or not row.get("name_en"):
            raise ValueError(f"Thiếu tên class cho class_id={class_id}.")
        mapping[class_id] = {
            "class_id": class_id,
            "name_vi": row["name_vi"],
            "name_en": row["name_en"],
            "train_crops": int(row["train_crops"]),
            "val_crops": int(row["val_crops"]),
        }
    if set(mapping) != CLASS_IDS:
        raise ValueError("Class mapping phải giữ nguyên class ID 0..51.")

    manifests = read_csv(IMAGE_MANIFEST)
    integrity_rows = read_csv(INTEGRITY_MANIFEST)
    integrity = {
        (row["split"], row["relative_path"]): row
        for row in integrity_rows
        if row["file_type"] == "classification_crop"
    }
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set()}
    seen_paths: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()
    class_counts: Counter[tuple[str, int]] = Counter()
    hash_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for row in tqdm(manifests, desc="Kiểm tra crop manifest"):
        split = row["split"]
        if split not in split_rows:
            raise ValueError(f"Split không được phép trong crop manifest: {split}")
        class_id = int(row["class_id"])
        if class_id not in CLASS_IDS:
            raise ValueError(f"class_id ngoài 0..51: {class_id}")
        relative_path = row["crop_path"].replace("\\", "/")
        expected_prefix = f"classification/64/{split}/{class_id:02d}/"
        if not relative_path.startswith(expected_prefix):
            raise ValueError(
                f"Crop path không khớp split/class ID: {relative_path}"
            )
        key = (split, relative_path)
        if key in seen_paths:
            raise ValueError(f"Crop lặp trong manifest: {relative_path}")
        seen_paths.add(key)

        integrity_row = integrity.get(key)
        if integrity_row is None:
            raise ValueError(f"Crop không có integrity record: {relative_path}")
        if int(integrity_row["class_id"]) != class_id:
            raise ValueError(f"class_id integrity không khớp: {relative_path}")
        if int(integrity_row["width"]) != 64 or int(integrity_row["height"]) != 64:
            raise ValueError(f"Integrity size không phải 64x64: {relative_path}")

        image_path = DATASET / Path(relative_path)
        if not image_path.resolve().is_relative_to(
            (CLASSIFICATION_ROOT / split).resolve()
        ):
            raise ValueError(f"Crop path vượt khỏi clean split: {relative_path}")
        if not image_path.is_file():
            raise FileNotFoundError(f"Thiếu crop trong clean_v1: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(
                f"Crop không đọc được hoặc sai shape: {image_path}; "
                f"shape={None if image is None else image.shape}"
            )
        md5 = hashlib.md5(image_path.read_bytes()).hexdigest()
        if md5 != integrity_row["md5"]:
            raise ValueError(f"MD5 không khớp file_integrity.csv: {relative_path}")
        hash_groups[md5].append(key)

        group_id = row["group_id"]
        if not group_id:
            raise ValueError(f"Thiếu group_id: {relative_path}")
        split_groups[split].add(group_id)
        split_rows[split].append({
            "split": split,
            "class_id": class_id,
            "path": image_path,
            "relative_path": relative_path,
            "source_image": row["source_image"],
            "group_id": group_id,
            "md5": md5,
        })
        counts[split] += 1
        class_counts[(split, class_id)] += 1

    for split in split_rows:
        split_root = CLASSIFICATION_ROOT / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục crop split: {split_root}")
        on_disk = {
            path.relative_to(DATASET).as_posix()
            for path in split_root.rglob("*")
            if path.is_file()
        }
        manifest_paths = {
            row["relative_path"] for row in split_rows[split]
        }
        if on_disk != manifest_paths:
            missing = sorted(manifest_paths - on_disk)[:5]
            unmanifested = sorted(on_disk - manifest_paths)[:5]
            raise ValueError(
                f"File crop trên đĩa không khớp manifest ({split}); "
                f"missing={missing}, unmanifested={unmanifested}"
            )

    if len(integrity) != sum(EXPECTED_COUNTS.values()):
        raise ValueError(
            "Số classification_crop trong file_integrity.csv không khớp "
            f"{sum(EXPECTED_COUNTS.values())}."
        )
    for split, expected in EXPECTED_COUNTS.items():
        if counts[split] != expected:
            raise ValueError(
                f"Số crop {split}={counts[split]}, kỳ vọng {expected}."
            )
        for class_id, class_info in mapping.items():
            if class_counts[(split, class_id)] != class_info[f"{split}_crops"]:
                raise ValueError(
                    f"Crop count lệch mapping: {split} class {class_id}: "
                    f"{class_counts[(split, class_id)]} != "
                    f"{class_info[f'{split}_crops']}"
                )
    if split_groups["train"] & split_groups["val"]:
        raise ValueError("Group leakage giữa train và validation.")

    duplicate_groups = [
        entries for entries in hash_groups.values() if len(entries) > 1
    ]
    if duplicate_groups:
        raise ValueError(
            f"Phát hiện {len(duplicate_groups)} nhóm crop trùng MD5; dừng trước train."
        )

    for split in split_rows:
        split_rows[split].sort(
            key=lambda row: (row["class_id"], row["relative_path"])
        )
    audit = {
        "dataset_version": "clean_v1",
        "train_crops": counts["train"],
        "validation_crops": counts["val"],
        "train_classes": len({
            row["class_id"] for row in split_rows["train"]
        }),
        "validation_classes_with_ground_truth": len({
            row["class_id"] for row in split_rows["val"]
        }),
        "group_overlap": 0,
        "duplicate_md5_groups": 0,
        "corrupt_or_missing_crops": 0,
        "metadata_test_accessed": metadata["test_accessed"],
        "validation_used_for_fit": False,
        "test_accessed": False,
        "unknown_images_used": False,
    }
    return split_rows, mapping, audit


def load_features(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    started = time.perf_counter()
    features: list[np.ndarray] = []
    labels: list[int] = []
    manifest_hash = hashlib.sha256()
    for row in tqdm(rows, desc=f"RGB 32x32 preprocessing: {split}"):
        image = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(f"Không đọc được crop hợp lệ: {row['path']}")
        feature = preprocess_for_svm(
            image,
            size=32,
            mode="rgb",
            blur=False,
            clahe=False,
        )
        if feature.shape != (3072,) or feature.dtype != np.float32:
            raise ValueError(
                f"Feature sai shape/dtype: {feature.shape}, {feature.dtype}"
            )
        features.append(feature)
        labels.append(row["class_id"])
        manifest_hash.update(
            f"{row['split']},{row['class_id']},{row['relative_path']},{row['md5']}\n"
            .encode("utf-8")
        )
    matrix = np.stack(features).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Feature matrix {split} chứa NaN/Inf.")
    return (
        matrix,
        np.asarray(labels, dtype=np.int64),
        time.perf_counter() - started,
        manifest_hash.hexdigest(),
    )


def per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mapping: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    labels = np.arange(52)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    predicted_support = np.bincount(y_pred, minlength=52)
    rows: list[dict[str, Any]] = []
    for index, class_id in enumerate(labels):
        present = int(support[index]) > 0
        rows.append({
            "class_id": int(class_id),
            "class_name_vi": mapping[int(class_id)]["name_vi"],
            "class_name_en": mapping[int(class_id)]["name_en"],
            "ground_truth_support": int(support[index]),
            "predicted_support": int(predicted_support[index]),
            "precision": float(precision[index]) if present else "N/A",
            "recall": float(recall[index]) if present else "N/A",
            "f1": float(f1[index]) if present else "N/A",
        })
    return rows


def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(19, 17), constrained_layout=True)
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", aspect="auto")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Số mẫu")
    ticks = np.arange(52)
    labels = [str(class_id) for class_id in ticks]
    axis.set_xticks(ticks, labels=labels, fontsize=7)
    axis.set_yticks(ticks, labels=labels, fontsize=7)
    axis.set_xlabel("Nhãn dự đoán (class ID)")
    axis.set_ylabel("Nhãn thực tế (class ID)")
    axis.set_title("Confusion matrix — SVM RGB 32×32, clean_v1 validation")
    axis.set_xticks(np.arange(-0.5, 52, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 52, 1), minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=0.25)
    axis.tick_params(which="minor", bottom=False, left=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def evaluate(
    model: SVC,
    x_val: np.ndarray,
    y_val: np.ndarray,
    mapping: dict[int, dict[str, Any]],
) -> tuple[
    dict[str, Any],
    np.ndarray,
    list[dict[str, Any]],
    list[dict[str, Any]],
    float,
]:
    started = time.perf_counter()
    predictions = model.predict(x_val)
    inference_seconds = time.perf_counter() - started
    y_pred = np.asarray(predictions, dtype=np.int64)
    if set(np.unique(y_pred)) - CLASS_IDS:
        raise ValueError("Model dự đoán class ID ngoài 0..51.")

    present_classes = np.unique(y_val)
    macro = precision_recall_fscore_support(
        y_val,
        y_pred,
        labels=present_classes,
        average="macro",
        zero_division=0,
    )
    weighted = precision_recall_fscore_support(
        y_val,
        y_pred,
        labels=present_classes,
        average="weighted",
        zero_division=0,
    )
    matrix = confusion_matrix(y_val, y_pred, labels=np.arange(52))
    report_rows = per_class_report(y_val, y_pred, mapping)
    confusion_rows: list[dict[str, Any]] = []
    for true_id in range(52):
        for predicted_id in range(52):
            confusion_rows.append({
                "true_class_id": true_id,
                "true_class_name_en": mapping[true_id]["name_en"],
                "predicted_class_id": predicted_id,
                "predicted_class_name_en": mapping[predicted_id]["name_en"],
                "count": int(matrix[true_id, predicted_id]),
            })
    pair_rows = [
        {
            "true_class_id": row["true_class_id"],
            "true_class_name_en": row["true_class_name_en"],
            "predicted_class_id": row["predicted_class_id"],
            "predicted_class_name_en": row["predicted_class_name_en"],
            "count": row["count"],
        }
        for row in confusion_rows
        if row["true_class_id"] != row["predicted_class_id"] and row["count"] > 0
    ]
    pair_rows.sort(key=lambda row: (-row["count"], row["true_class_id"], row["predicted_class_id"]))
    summary = {
        "validation_samples": int(len(y_val)),
        "validation_classes_with_ground_truth": int(len(present_classes)),
        "validation_classes_without_ground_truth": sorted(
            CLASS_IDS - set(int(value) for value in present_classes)
        ),
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "inference_seconds_total": inference_seconds,
        "inference_seconds_per_crop": inference_seconds / len(y_val),
        "inference_crops_per_second": len(y_val) / inference_seconds if inference_seconds else 0.0,
        "incorrect_predictions": int(len(y_val) - np.trace(matrix)),
        "nonzero_off_diagonal_class_pairs": len(pair_rows),
        "macro_metric_scope": "43 classes with validation ground truth; 9 absent classes reported N/A",
    }
    return summary, matrix, report_rows, pair_rows, inference_seconds


def save_artifacts(
    model: SVC,
    mapping: dict[int, dict[str, Any]],
    audit: dict[str, Any],
    metrics: dict[str, Any],
    matrix: np.ndarray,
    report_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    train_features_seconds: float,
    val_features_seconds: float,
    train_hash: str,
    fit_seconds: float,
    sample_crop_path: Path,
) -> dict[str, Any]:
    if MODEL_DIR.exists():
        raise FileExistsError(f"Từ chối ghi đè model directory: {MODEL_DIR}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Từ chối ghi đè report directory: {REPORT_DIR}")
    MODEL_DIR.mkdir(parents=True)
    REPORT_DIR.mkdir(parents=True)

    model_path = MODEL_DIR / "svm_model.joblib"
    mapping_path = MODEL_DIR / "class_mapping.json"
    preprocessing_path = MODEL_DIR / "preprocessing_config.json"
    metadata_path = MODEL_DIR / "metadata.json"
    joblib.dump(model, model_path, compress=3)

    class_mapping_payload = {
        "dataset_version": "clean_v1",
        "class_count": 52,
        "classes": [
            {
                "class_id": class_id,
                "name_vi": mapping[class_id]["name_vi"],
                "name_en": mapping[class_id]["name_en"],
            }
            for class_id in range(52)
        ],
    }
    mapping_path.write_text(
        json.dumps(class_mapping_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    preprocessing_path.write_text(
        json.dumps(PREPROCESSING_CONFIG, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model_hash = sha256_file(model_path)
    metadata = {
        "artifact_type": "52_class_traffic_sign_classifier",
        "stage": "stage6c",
        "dataset_version": "clean_v1",
        "model_version": "clean_v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_file": model_path.name,
        "model_sha256": model_hash,
        "training_scope": {
            "train_samples": audit["train_crops"],
            "training_classes": audit["train_classes"],
            "train_manifest_sha256": train_hash,
            "validation_used_for_fit": False,
            "test_accessed": False,
            "unknown_images_used": False,
        },
        "validation": metrics,
        "preprocessing": PREPROCESSING_CONFIG,
        "model_parameters": MODEL_PARAMS,
        "training_seconds": fit_seconds,
        "training_preprocessing_seconds": train_features_seconds,
        "validation_preprocessing_seconds": val_features_seconds,
        "software": {
            "scikit_learn": __import__("sklearn").__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    write_csv(
        REPORT_DIR / "classification_metrics.csv",
        [{
            **metrics,
            "train_samples": audit["train_crops"],
            "training_classes": audit["train_classes"],
            "training_seconds": fit_seconds,
            "training_preprocessing_seconds": train_features_seconds,
            "validation_preprocessing_seconds": val_features_seconds,
            "model_kernel": MODEL_PARAMS["kernel"],
            "C": MODEL_PARAMS["C"],
            "gamma": MODEL_PARAMS["gamma"],
            "class_weight": "none",
            "pca": False,
            "train_manifest_sha256": train_hash,
        }],
        [
            "validation_samples", "validation_classes_with_ground_truth",
            "validation_classes_without_ground_truth", "accuracy",
            "macro_precision", "macro_recall", "macro_f1", "weighted_precision",
            "weighted_recall", "weighted_f1", "inference_seconds_total",
            "inference_seconds_per_crop", "inference_crops_per_second",
            "incorrect_predictions", "nonzero_off_diagonal_class_pairs",
            "macro_metric_scope", "train_samples", "training_classes",
            "training_seconds", "training_preprocessing_seconds",
            "validation_preprocessing_seconds", "model_kernel", "C", "gamma",
            "class_weight", "pca", "train_manifest_sha256", "fit_warnings",
        ],
    )
    write_csv(
        REPORT_DIR / "classification_report.csv",
        report_rows,
        [
            "class_id", "class_name_vi", "class_name_en",
            "ground_truth_support", "predicted_support", "precision", "recall", "f1",
        ],
    )
    matrix_rows = [
        {
            "true_class_id": class_id,
            **{
                f"predicted_{predicted_id:02d}": int(matrix[class_id, predicted_id])
                for predicted_id in range(52)
            },
        }
        for class_id in range(52)
    ]
    write_csv(
        REPORT_DIR / "confusion_matrix.csv",
        matrix_rows,
        ["true_class_id", *[f"predicted_{class_id:02d}" for class_id in range(52)]],
    )
    write_csv(
        REPORT_DIR / "top_confusions.csv",
        pair_rows,
        [
            "true_class_id", "true_class_name_en", "predicted_class_id",
            "predicted_class_name_en", "count",
        ],
    )
    plot_confusion_matrix(
        matrix, REPORT_DIR / "confusion_matrix.png"
    )
    (REPORT_DIR / "training_config.json").write_text(
        json.dumps(
            {
                "dataset_version": "clean_v1",
                "train_samples": audit["train_crops"],
                "validation_samples": audit["validation_crops"],
                "class_ids": list(range(52)),
                "model": MODEL_PARAMS,
                "preprocessing": PREPROCESSING_CONFIG,
                "validation_used_for_fit": False,
                "test_accessed": False,
                "unknown_images_used": False,
                "train_manifest_sha256": train_hash,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Kiểm tra bundle vừa lưu qua API công khai, so với model đang trong bộ nhớ.
    loaded_model = load_model()
    if set(int(value) for value in loaded_model.model.classes_) != CLASS_IDS:
        raise RuntimeError("Model nạp lại không có đủ 52 class ID.")
    sample = cv2.imread(str(sample_crop_path), cv2.IMREAD_COLOR)
    if sample is None or sample.shape != (64, 64, 3):
        raise OSError(f"Không đọc được crop para kiểm tra load model: {sample_crop_path}")
    loaded_prediction = predict_crop(sample, loaded_model)
    expected_prediction = int(model.predict(
        preprocess_for_svm(sample, size=32, mode="rgb")
        .reshape(1, -1)
    )[0])
    if loaded_prediction.class_id != expected_prediction:
        raise RuntimeError("Prediction sau load_model() không khớp model gốc.")
    if sha256_file(model_path) != model_hash:
        raise RuntimeError("SHA-256 model thay đổi sau khi lưu/nạp lại.")
    metadata["reload_check"] = {
        "passed": True,
        "sample_class_id": loaded_prediction.class_id,
        "prediction_matches_in_memory_model": True,
        "model_sha256_verified": sha256_file(model_path) == model_hash,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Stage 6C — Clean 52-class SVM",
        "",
        "- Phạm vi: classification độc lập trên `clean_v1`; chỉ đọc crop từ `classification/64/train` và `classification/64/val`.",
        "- Train: **4.755 crops / 52 lớp**. Validation: **802 crops / 43 lớp có ground truth**. Không đọc test/unknown.",
        "- Preprocessing: BGR crop → RGB → resize 32×32 bằng INTER_AREA → float32 chia 255 → flatten C-order (3.072 features).",
        "- Model baseline: SVC RBF, C=1, gamma=scale, class_weight=None, không PCA, không probability calibration.",
        "- Validation chỉ dùng để đánh giá; không HPO và không fit scaler/preprocessing học tham số.",
        "",
        "## Metrics validation",
        "",
        "| Metric | Giá trị |",
        "|---|---:|",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Macro precision (43 lớp có GT) | {metrics['macro_precision']:.4f} |",
        f"| Macro recall (43 lớp có GT) | {metrics['macro_recall']:.4f} |",
        f"| Macro F1 (43 lớp có GT) | {metrics['macro_f1']:.4f} |",
        f"| Weighted precision | {metrics['weighted_precision']:.4f} |",
        f"| Weighted recall | {metrics['weighted_recall']:.4f} |",
        f"| Weighted F1 | {metrics['weighted_f1']:.4f} |",
        f"| Validation inference (802 crops) | {metrics['inference_seconds_total']:.4f} giây |",
        f"| Inference trung bình/crop | {metrics['inference_seconds_per_crop']:.6f} giây |",
        f"| Training fit | {fit_seconds:.4f} giây |",
        f"| Train preprocessing | {train_features_seconds:.4f} giây |",
        f"| Validation preprocessing | {val_features_seconds:.4f} giây |",
        "",
        "Macro metrics chỉ tính trên 43 lớp có validation ground truth. 9 lớp không có validation sample được ghi `N/A` trong `classification_report.csv`; kết quả không đại diện cho validation đầy đủ 52 lớp.",
        "",
        "## Nhầm lẫn nổi bật",
        "",
    ]
    if pair_rows:
        lines.extend([
            "| True class | Predicted class | Số mẫu |",
            "|---|---|---:|",
        ])
        for pair in pair_rows[:10]:
            lines.append(
                f"| {pair['true_class_id']} — {pair['true_class_name_en']} | "
                f"{pair['predicted_class_id']} — {pair['predicted_class_name_en']} | "
                f"{pair['count']} |"
            )
    else:
        lines.append("Không có cặp nhầm class khác 0.")
    lines.extend([
        "",
        "Xem `top_confusions.csv` để biết tất cả cặp nhầm có count > 0; `confusion_matrix.csv/png` lưu ma trận cố định 52×52.",
        "",
        "## Kiểm tra dữ liệu và model",
        "",
        f"- Crop train/val: {audit['train_crops']}/{audit['validation_crops']}; mỗi file khớp manifest, class mapping, kích thước 64×64 và MD5 integrity.",
        "- Duplicate MD5 crops: 0; group overlap train/validation: 0.",
        "- Model được lưu rồi nạp lại qua `load_model()`; prediction mẫu khớp model đang chạy.",
        f"- Model SHA-256: `{model_hash}`.",
        "- Không truy cập test/unknown; không sửa dataset; không dùng Candidate Generator hoặc Background Gate.",
        "",
        "## API tái sử dụng",
        "",
        "```python",
        "from traditional_ml.clean_v1_classifier import load_model, predict",
        "classifier = load_model()",
        "prediction = predict(bgr_crop, classifier)",
        "print(prediction.class_id, prediction.class_name, prediction.decision_score)",
        "```",
        "",
        "## Bước tiếp theo đề xuất",
        "",
        "1. Rà soát class-wise metrics và các cặp nhầm; cân nhắc một so sánh `class_weight='balanced'` hoặc vài cấu hình C/gamma nhỏ, không mở rộng HPO.",
        "2. Nếu classifier được chấp nhận, tích hợp vào pipeline detection sau khi Candidate Generator được cải thiện/đánh giá lại; phase này không đánh giá detection.",
    ])
    (REPORT_DIR / "stage6c_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    if MODEL_DIR.exists():
        raise FileExistsError(f"Từ chối ghi đè model directory: {MODEL_DIR}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Từ chối ghi đè report directory: {REPORT_DIR}")

    split_rows, mapping, audit = audit_dataset()
    x_train, y_train, train_features_seconds, train_hash = load_features(
        split_rows["train"], "train"
    )
    x_val, y_val, val_features_seconds, _ = load_features(
        split_rows["val"], "val"
    )
    if x_train.shape != (EXPECTED_COUNTS["train"], 3072):
        raise ValueError(f"Train feature shape sai: {x_train.shape}")
    if x_val.shape != (EXPECTED_COUNTS["val"], 3072):
        raise ValueError(f"Validation feature shape sai: {x_val.shape}")
    if set(np.unique(y_train)) != CLASS_IDS:
        raise ValueError("Train feature labels không đủ class ID 0..51.")
    if len(np.unique(y_val)) != 43:
        raise ValueError("Validation phải có đúng 43 class có ground truth.")

    model = SVC(
        kernel=MODEL_PARAMS["kernel"],
        C=MODEL_PARAMS["C"],
        gamma=MODEL_PARAMS["gamma"],
        class_weight=MODEL_PARAMS["class_weight"],
        probability=MODEL_PARAMS["probability"],
        decision_function_shape=MODEL_PARAMS["decision_function_shape"],
        cache_size=MODEL_PARAMS["cache_size_mb"],
        random_state=MODEL_PARAMS["random_state"],
    )
    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    fit_warnings = [str(item.message) for item in caught]
    if set(int(value) for value in model.classes_) != CLASS_IDS:
        raise RuntimeError("Model sau fit không giữ đủ 52 class ID.")

    metrics, matrix, report_rows, pair_rows, _ = evaluate(
        model, x_val, y_val, mapping
    )
    metrics["fit_warnings"] = fit_warnings
    metadata = save_artifacts(
        model=model,
        mapping=mapping,
        audit=audit,
        metrics=metrics,
        matrix=matrix,
        report_rows=report_rows,
        pair_rows=pair_rows,
        train_features_seconds=train_features_seconds,
        val_features_seconds=val_features_seconds,
        train_hash=train_hash,
        fit_seconds=fit_seconds,
        sample_crop_path=split_rows["val"][0]["path"],
    )
    print(json.dumps({
        "metrics": metrics,
        "fit_seconds": fit_seconds,
        "train_preprocessing_seconds": train_features_seconds,
        "validation_preprocessing_seconds": val_features_seconds,
        "model_dir": str(MODEL_DIR),
        "report_dir": str(REPORT_DIR),
        "model_sha256": metadata["model_sha256"],
        "reload_check": metadata["reload_check"],
        "test_accessed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

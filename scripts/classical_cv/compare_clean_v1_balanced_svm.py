"""Compare the saved clean_v1 baseline with one class-balanced SVM."""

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

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Initialize package before importing submodules; detector/image_processing has an existing cycle.
import traditional_ml  # noqa: F401
from traditional_ml.clean_v1_classifier import load_model
from traditional_ml.preprocessing import preprocess_for_svm


DATASET = ROOT / "data" / "processed" / "clean_v1"
METADATA_DIR = DATASET / "metadata"
CLASSIFICATION_ROOT = DATASET / "classification" / "64"
CLASSIFICATION_MANIFEST = METADATA_DIR / "classification_manifest.csv"
INTEGRITY_MANIFEST = METADATA_DIR / "file_integrity.csv"
CLASS_MAPPING_FILE = METADATA_DIR / "class_mapping.csv"
DATASET_METADATA_FILE = METADATA_DIR / "dataset_metadata.json"

BASELINE_MODEL_DIR = ROOT / "models" / "svm" / "clean_v1" / "classifier_baseline"
BASELINE_REPORT_DIR = ROOT / "reports" / "stage6b" / "clean_v1" / "classifier_svm"
BASELINE_MODEL_FILE = BASELINE_MODEL_DIR / "svm_model.joblib"
BASELINE_METADATA_FILE = BASELINE_MODEL_DIR / "metadata.json"
BASELINE_PREPROCESSING_FILE = BASELINE_MODEL_DIR / "preprocessing_config.json"
BASELINE_MAPPING_FILE = BASELINE_MODEL_DIR / "class_mapping.json"
BASELINE_METRICS_FILE = BASELINE_REPORT_DIR / "classification_metrics.csv"

OUTPUT_DIR = ROOT / "reports" / "stage6c1"
BALANCED_MODEL_DIR = ROOT / "models" / "svm" / "clean_v1" / "classifier_balanced"
CLASS_IDS = set(range(52))
EXPECTED_COUNTS = {"train": 4755, "val": 802}
EXPECTED_VALIDATION_CLASSES = 43
BALANCED_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "class_weight": "balanced",
    "probability": False,
    "decision_function_shape": "ovr",
    "cache_size_mb": 512,
    "random_state": 42,
}
EXPECTED_PREPROCESSING = {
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
RARE_GROUPS = (
    ("Very few (<=10 train)", 0, 10),
    ("Few (11-30 train)", 11, 30),
    ("More (>30 train)", 31, 10**9),
)

matplotlib.use("Agg")
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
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


def load_and_audit_data() -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[int, dict[str, Any]],
    dict[str, Any],
]:
    required = (
        CLASSIFICATION_MANIFEST,
        INTEGRITY_MANIFEST,
        CLASS_MAPPING_FILE,
        DATASET_METADATA_FILE,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing clean_v1 metadata:\n" + "\n".join(missing))

    dataset_meta = json.loads(DATASET_METADATA_FILE.read_text(encoding="utf-8"))
    if dataset_meta.get("dataset_version") != "clean_v1":
        raise ValueError("Expected dataset_version=clean_v1.")
    if dataset_meta.get("test_accessed") is not False:
        raise ValueError("Dataset metadata does not attest test isolation.")
    for split, expected in EXPECTED_COUNTS.items():
        actual = dataset_meta.get("counts", {}).get(split, {}).get("classification_crops_64")
        if actual != expected:
            raise ValueError(f"{split} crop count in metadata: {actual}, expected {expected}.")

    mapping: dict[int, dict[str, Any]] = {}
    for row in read_csv(CLASS_MAPPING_FILE):
        class_id = int(row["class_id"])
        if class_id in mapping:
            raise ValueError(f"Duplicate class ID in mapping: {class_id}")
        mapping[class_id] = {
            "class_id": class_id,
            "name_vi": row["name_vi"],
            "name_en": row["name_en"],
            "train_crops": int(row["train_crops"]),
            "val_crops": int(row["val_crops"]),
        }
    if set(mapping) != CLASS_IDS:
        raise ValueError("Clean class mapping must contain class IDs 0..51.")

    integrity = {
        (row["split"], row["relative_path"]): row
        for row in read_csv(INTEGRITY_MANIFEST)
        if row["file_type"] == "classification_crop"
    }
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    counts: Counter[str] = Counter()
    class_counts: Counter[tuple[str, int]] = Counter()
    seen: set[tuple[str, str]] = set()
    group_ids: dict[str, set[str]] = {"train": set(), "val": set()}
    md5_to_paths: dict[str, list[str]] = defaultdict(list)

    for row in tqdm(read_csv(CLASSIFICATION_MANIFEST), desc="Auditing clean crops"):
        split = row["split"]
        if split not in rows_by_split:
            raise ValueError(f"Disallowed split in crop manifest: {split}")
        class_id = int(row["class_id"])
        if class_id not in CLASS_IDS:
            raise ValueError(f"Unexpected class ID: {class_id}")
        relative_path = row["crop_path"].replace("\\", "/")
        expected_prefix = f"classification/64/{split}/{class_id:02d}/"
        if not relative_path.startswith(expected_prefix):
            raise ValueError(f"Unexpected crop path/class/split: {relative_path}")
        key = (split, relative_path)
        if key in seen:
            raise ValueError(f"Duplicate manifest crop: {relative_path}")
        seen.add(key)

        integrity_row = integrity.get(key)
        if integrity_row is None:
            raise ValueError(f"Missing integrity record for {relative_path}")
        if (
            int(integrity_row["class_id"]) != class_id
            or int(integrity_row["width"]) != 64
            or int(integrity_row["height"]) != 64
        ):
            raise ValueError(f"Integrity metadata mismatch: {relative_path}")

        crop_path = DATASET / Path(relative_path)
        if not crop_path.resolve().is_relative_to(
            (CLASSIFICATION_ROOT / split).resolve()
        ):
            raise ValueError(f"Crop path escapes clean split: {relative_path}")
        if not crop_path.is_file():
            raise FileNotFoundError(f"Missing clean crop: {crop_path}")
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(f"Invalid crop image or shape: {crop_path}")
        md5 = hashlib.md5(crop_path.read_bytes()).hexdigest()
        if md5 != integrity_row["md5"]:
            raise ValueError(f"MD5 mismatch for {relative_path}")
        md5_to_paths[md5].append(relative_path)

        group_id = row["group_id"]
        if not group_id:
            raise ValueError(f"Missing group ID: {relative_path}")
        group_ids[split].add(group_id)
        rows_by_split[split].append({
            "split": split,
            "class_id": class_id,
            "path": crop_path,
            "relative_path": relative_path,
            "group_id": group_id,
            "md5": md5,
        })
        counts[split] += 1
        class_counts[(split, class_id)] += 1

    if len(integrity) != sum(EXPECTED_COUNTS.values()):
        raise ValueError("Unexpected clean crop count in file_integrity.csv.")
    for split, expected in EXPECTED_COUNTS.items():
        if counts[split] != expected:
            raise ValueError(f"{split} crops={counts[split]}, expected {expected}.")
        for class_id, info in mapping.items():
            if class_counts[(split, class_id)] != info[f"{split}_crops"]:
                raise ValueError(
                    f"Per-class crop count mismatch: {split}, class {class_id}."
                )
        split_root = CLASSIFICATION_ROOT / split
        files_on_disk = {
            path.relative_to(DATASET).as_posix()
            for path in split_root.rglob("*")
            if path.is_file()
        }
        manifest_files = {
            row["relative_path"] for row in rows_by_split[split]
        }
        if files_on_disk != manifest_files:
            raise ValueError(f"Unmanifested or missing files in clean {split} directory.")

    if group_ids["train"] & group_ids["val"]:
        raise ValueError("Train/validation group leakage detected.")
    duplicates = [paths for paths in md5_to_paths.values() if len(paths) > 1]
    if duplicates:
        raise ValueError(f"Detected {len(duplicates)} duplicate MD5 crop groups.")
    if len({row["class_id"] for row in rows_by_split["val"]}) != EXPECTED_VALIDATION_CLASSES:
        raise ValueError("Validation class coverage differs from the expected 43 classes.")

    for split in rows_by_split:
        rows_by_split[split].sort(
            key=lambda row: (row["class_id"], row["relative_path"])
        )
    return rows_by_split, mapping, {
        "dataset_version": "clean_v1",
        "train_samples": counts["train"],
        "validation_samples": counts["val"],
        "training_classes": len({row["class_id"] for row in rows_by_split["train"]}),
        "validation_classes_with_ground_truth": EXPECTED_VALIDATION_CLASSES,
        "group_overlap": 0,
        "duplicate_md5_groups": 0,
        "missing_or_corrupt_crops": 0,
        "test_accessed": False,
        "unknown_images_used": False,
    }


def load_features(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    start = time.perf_counter()
    features: list[np.ndarray] = []
    labels: list[int] = []
    manifest_digest = hashlib.sha256()
    for row in tqdm(rows, desc=f"Preprocessing {split} crops"):
        image = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(f"Crop read failed or changed after audit: {row['path']}")
        feature = preprocess_for_svm(
            image, size=32, mode="rgb", blur=False, clahe=False
        )
        if feature.shape != (3072,) or feature.dtype != np.float32:
            raise ValueError(f"Unexpected feature shape/dtype: {feature.shape}/{feature.dtype}")
        features.append(feature)
        labels.append(row["class_id"])
        manifest_digest.update(
            f"{split},{row['class_id']},{row['relative_path']},{row['md5']}\n".encode()
        )
    matrix = np.stack(features).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite {split} features.")
    return matrix, np.asarray(labels, dtype=np.int64), time.perf_counter() - start, manifest_digest.hexdigest()


def validate_baseline() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    required = (
        BASELINE_MODEL_FILE,
        BASELINE_METADATA_FILE,
        BASELINE_PREPROCESSING_FILE,
        BASELINE_MAPPING_FILE,
        BASELINE_METRICS_FILE,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Stage 6C baseline artifacts:\n" + "\n".join(missing))

    metadata = json.loads(BASELINE_METADATA_FILE.read_text(encoding="utf-8"))
    preprocessing = json.loads(BASELINE_PREPROCESSING_FILE.read_text(encoding="utf-8"))
    if metadata.get("stage") != "stage6c" or metadata.get("dataset_version") != "clean_v1":
        raise ValueError("Saved baseline is not the clean_v1 Stage 6C model.")
    if metadata.get("model_sha256") != sha256_file(BASELINE_MODEL_FILE):
        raise ValueError("Saved baseline model SHA-256 does not match metadata.")
    if metadata.get("training_scope", {}).get("train_samples") != EXPECTED_COUNTS["train"]:
        raise ValueError("Baseline was not trained on the expected clean train count.")
    if metadata.get("training_scope", {}).get("validation_used_for_fit") is not False:
        raise ValueError("Baseline metadata does not confirm validation-only evaluation.")
    if metadata.get("training_scope", {}).get("test_accessed") is not False:
        raise ValueError("Baseline metadata does not confirm no test access.")
    if metadata.get("model_parameters", {}).get("class_weight") is not None:
        raise ValueError("Saved baseline is not class_weight=None.")
    if (
        metadata.get("model_parameters", {}).get("kernel") != "rbf"
        or metadata.get("model_parameters", {}).get("C") != 1.0
        or metadata.get("model_parameters", {}).get("gamma") != "scale"
    ):
        raise ValueError("Saved baseline model parameters differ from Stage 6C baseline.")
    if preprocessing != EXPECTED_PREPROCESSING:
        raise ValueError("Stage 6C preprocessing differs from the expected configuration.")

    mapping_payload = json.loads(BASELINE_MAPPING_FILE.read_text(encoding="utf-8"))
    baseline_mapping = {
        int(item["class_id"]): (item["name_vi"], item["name_en"])
        for item in mapping_payload.get("classes", [])
    }
    clean_mapping = {
        int(row["class_id"]): (row["name_vi"], row["name_en"])
        for row in read_csv(CLASS_MAPPING_FILE)
    }
    if baseline_mapping != clean_mapping:
        raise ValueError("Stage 6C class mapping differs from clean_v1 mapping.")
    saved_metrics = read_csv(BASELINE_METRICS_FILE)
    if len(saved_metrics) != 1:
        raise ValueError("Expected exactly one Stage 6C baseline metrics row.")
    return load_model(BASELINE_MODEL_DIR), metadata, saved_metrics[0]


def metric_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    present = np.unique(y_true)
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(52))
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
    }
    return result, matrix


def classification_rows(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mapping: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(52),
        average=None,
        zero_division=0,
    )
    predicted_support = np.bincount(y_pred, minlength=52)
    return [
        {
            "class_id": class_id,
            "class_name_vi": mapping[class_id]["name_vi"],
            "class_name_en": mapping[class_id]["name_en"],
            "train_support": mapping[class_id]["train_crops"],
            "ground_truth_support": int(support[class_id]),
            "predicted_support": int(predicted_support[class_id]),
            "precision": float(precision[class_id]) if support[class_id] else "N/A",
            "recall": float(recall[class_id]) if support[class_id] else "N/A",
            "f1": float(f1[class_id]) if support[class_id] else "N/A",
        }
        for class_id in range(52)
    ]


def confusion_csv_rows(
    matrix: np.ndarray,
    mapping: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "true_class_id": class_id,
            "true_class_name_en": mapping[class_id]["name_en"],
            **{
                f"predicted_{predicted_id:02d}": int(matrix[class_id, predicted_id])
                for predicted_id in range(52)
            },
        }
        for class_id in range(52)
    ]


def plot_confusion(
    matrix: np.ndarray,
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(19, 17), constrained_layout=True)
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=axis, label="Số mẫu")
    ticks = np.arange(52)
    axis.set_xticks(ticks, labels=[str(value) for value in ticks], fontsize=7)
    axis.set_yticks(ticks, labels=[str(value) for value in ticks], fontsize=7)
    axis.set_xlabel("Nhãn dự đoán (class ID)")
    axis.set_ylabel("Nhãn thực tế (class ID)")
    axis.set_title("Confusion matrix — Balanced SVM, clean_v1 validation")
    axis.set_xticks(np.arange(-0.5, 52, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 52, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.25)
    axis.tick_params(which="minor", bottom=False, left=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_comparison(
    comparison: list[dict[str, Any]],
    rare_group_rows: list[dict[str, Any]],
    output: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    metric_names = ["macro_f1", "macro_recall", "weighted_f1", "accuracy"]
    labels = ["Macro-F1", "Macro recall", "Weighted-F1", "Accuracy"]
    values = {
        name: [
            float(next(row[name] for row in comparison if row["model"] == model))
            for model in ("baseline", "balanced")
        ]
        for name in metric_names
    }
    x = np.arange(len(labels))
    width = 0.36
    axes[0].bar(x - width / 2, [values[name][0] for name in metric_names], width, label="Baseline")
    axes[0].bar(x + width / 2, [values[name][1] for name in metric_names], width, label="Balanced")
    axes[0].set_xticks(x, labels=labels, rotation=15)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Điểm số")
    axes[0].set_title("So sánh metric validation")
    axes[0].legend()
    group_labels = [row["train_frequency_group"] for row in rare_group_rows]
    group_metrics = ["mean_recall_baseline", "mean_recall_balanced"]
    group_values = [
        [
            float(row[metric]) if row[metric] != "N/A" else 0.0
            for row in rare_group_rows
        ]
        for metric in group_metrics
    ]
    gx = np.arange(len(group_labels))
    axes[1].bar(gx - width / 2, group_values[0], width, label="Baseline recall")
    axes[1].bar(gx + width / 2, group_values[1], width, label="Balanced recall")
    axes[1].set_xticks(gx, labels=group_labels, rotation=15, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Recall macro trên lớp trong nhóm")
    axes[1].set_title("Recall theo tần suất train")
    axes[1].legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def get_confusions(
    matrix: np.ndarray,
    mapping: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for true_id in range(52):
        for predicted_id in range(52):
            count = int(matrix[true_id, predicted_id])
            if true_id != predicted_id and count:
                rows.append({
                    "true_class_id": true_id,
                    "true_class_name_en": mapping[true_id]["name_en"],
                    "predicted_class_id": predicted_id,
                    "predicted_class_name_en": mapping[predicted_id]["name_en"],
                    "count": count,
                })
    return sorted(
        rows,
        key=lambda row: (-row["count"], row["true_class_id"], row["predicted_class_id"]),
    )


def compare_few_shot(
    baseline_report: list[dict[str, Any]],
    balanced_report: list[dict[str, Any]],
    mapping: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_by_id = {row["class_id"]: row for row in baseline_report}
    balanced_by_id = {row["class_id"]: row for row in balanced_report}
    per_class = []
    for class_id in range(52):
        base = base_by_id[class_id]
        balanced = balanced_by_id[class_id]
        per_class.append({
            "class_id": class_id,
            "class_name_vi": mapping[class_id]["name_vi"],
            "class_name_en": mapping[class_id]["name_en"],
            "train_support": mapping[class_id]["train_crops"],
            "ground_truth_support": base["ground_truth_support"],
            "frequency_group": next(
                name for name, low, high in RARE_GROUPS
                if low <= mapping[class_id]["train_crops"] <= high
            ),
            "baseline_recall": base["recall"],
            "balanced_recall": balanced["recall"],
            "recall_delta": (
                float(balanced["recall"]) - float(base["recall"])
                if base["recall"] != "N/A" else "N/A"
            ),
            "baseline_f1": base["f1"],
            "balanced_f1": balanced["f1"],
            "f1_delta": (
                float(balanced["f1"]) - float(base["f1"])
                if base["f1"] != "N/A" else "N/A"
            ),
            "baseline_precision": base["precision"],
            "balanced_precision": balanced["precision"],
        })

    groups = []
    for group_name, low, high in RARE_GROUPS:
        members = [
            row for row in per_class
            if low <= row["train_support"] <= high
            and row["ground_truth_support"] > 0
        ]
        groups.append({
            "train_frequency_group": group_name,
            "train_samples_min": low,
            "train_samples_max": high,
            "class_count_in_group": sum(
                low <= mapping[class_id]["train_crops"] <= high
                for class_id in range(52)
            ),
            "validation_classes_in_group": len(members),
            "mean_recall_baseline": (
                float(np.mean([float(row["baseline_recall"]) for row in members]))
                if members else "N/A"
            ),
            "mean_recall_balanced": (
                float(np.mean([float(row["balanced_recall"]) for row in members]))
                if members else "N/A"
            ),
            "mean_f1_baseline": (
                float(np.mean([float(row["baseline_f1"]) for row in members]))
                if members else "N/A"
            ),
            "mean_f1_balanced": (
                float(np.mean([float(row["balanced_f1"]) for row in members]))
                if members else "N/A"
            ),
        })
    return per_class, groups


def choose_recommendation(
    baseline: dict[str, Any],
    balanced: dict[str, Any],
    rare_groups: list[dict[str, Any]],
) -> tuple[str, str]:
    delta_macro_f1 = balanced["macro_f1"] - baseline["macro_f1"]
    delta_accuracy = balanced["accuracy"] - baseline["accuracy"]
    delta_weighted_f1 = balanced["weighted_f1"] - baseline["weighted_f1"]
    low_groups = [
        row for row in rare_groups
        if row["train_frequency_group"] != "More (>30 train)"
        and row["validation_classes_in_group"] > 0
    ]
    low_recall_delta = (
        float(np.mean([
            float(row["mean_recall_balanced"]) - float(row["mean_recall_baseline"])
            for row in low_groups
        ]))
        if low_groups else 0.0
    )
    if (
        delta_macro_f1 >= 0.02
        and low_recall_delta > 0
        and delta_accuracy >= -0.03
        and delta_weighted_f1 >= -0.03
    ):
        return (
            "Chọn Balanced",
            "Balanced tăng Macro-F1 ít nhất 2 điểm phần trăm, cải thiện recall trung bình ở nhóm ít mẫu và làm giảm Accuracy/Weighted-F1 không quá 3 điểm phần trăm.",
        )
    if delta_macro_f1 <= 0 or low_recall_delta <= 0:
        return (
            "Chọn Baseline",
            "Balanced không cải thiện đồng thời Macro-F1 và recall trung bình của nhóm lớp ít mẫu.",
        )
    return (
        "Chưa đủ bằng chứng",
        "Balanced có trade-off chưa đáp ứng tiêu chí thực tiễn đã đặt trước; validation một lần chưa đủ để chọn dứt khoát.",
    )


def plot_and_write_report(
    baseline_metrics: dict[str, Any],
    balanced_metrics: dict[str, Any],
    baseline_report: list[dict[str, Any]],
    balanced_report: list[dict[str, Any]],
    baseline_matrix: np.ndarray,
    balanced_matrix: np.ndarray,
    per_class: list[dict[str, Any]],
    rare_groups: list[dict[str, Any]],
    mapping: dict[int, dict[str, Any]],
    timing: dict[str, float],
    baseline_metadata: dict[str, Any],
    balanced_hash: str,
    balanced_fit_seconds: float,
) -> str:
    metric_keys = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    )
    comparison = []
    for model_name, metrics in (
        ("baseline", baseline_metrics),
        ("balanced", balanced_metrics),
    ):
        comparison.append({
            "model": model_name,
            **{key: metrics[key] for key in metric_keys},
            "preprocessing_train_seconds_shared": timing["train_preprocess_seconds"],
            "preprocessing_validation_seconds_shared": timing["val_preprocess_seconds"],
            "training_seconds": (
                baseline_metadata["training_seconds"]
                if model_name == "baseline" else balanced_fit_seconds
            ),
            "inference_seconds_total": metrics["inference_seconds_total"],
            "inference_seconds_per_crop": metrics["inference_seconds_per_crop"],
            "inference_crops_per_second": metrics["inference_crops_per_second"],
            "train_samples": EXPECTED_COUNTS["train"],
            "validation_samples": EXPECTED_COUNTS["val"],
            "validation_classes_with_ground_truth": EXPECTED_VALIDATION_CLASSES,
        })
    comparison.append({
        "model": "balanced_minus_baseline",
        **{
            key: balanced_metrics[key] - baseline_metrics[key]
            for key in metric_keys
        },
        "preprocessing_train_seconds_shared": 0.0,
        "preprocessing_validation_seconds_shared": 0.0,
        "training_seconds": balanced_fit_seconds - baseline_metadata["training_seconds"],
        "inference_seconds_total": (
            balanced_metrics["inference_seconds_total"]
            - baseline_metrics["inference_seconds_total"]
        ),
        "inference_seconds_per_crop": (
            balanced_metrics["inference_seconds_per_crop"]
            - baseline_metrics["inference_seconds_per_crop"]
        ),
        "inference_crops_per_second": (
            balanced_metrics["inference_crops_per_second"]
            - baseline_metrics["inference_crops_per_second"]
        ),
        "train_samples": EXPECTED_COUNTS["train"],
        "validation_samples": EXPECTED_COUNTS["val"],
        "validation_classes_with_ground_truth": EXPECTED_VALIDATION_CLASSES,
    })

    write_csv(
        OUTPUT_DIR / "metrics_comparison.csv",
        comparison,
        [
            "model", *metric_keys, "preprocessing_train_seconds_shared",
            "preprocessing_validation_seconds_shared", "training_seconds",
            "inference_seconds_total", "inference_seconds_per_crop",
            "inference_crops_per_second", "train_samples", "validation_samples",
            "validation_classes_with_ground_truth",
        ],
    )
    class_fields = [
        "class_id", "class_name_vi", "class_name_en", "train_support",
        "ground_truth_support", "predicted_support", "precision", "recall", "f1",
    ]
    write_csv(
        OUTPUT_DIR / "classification_report_baseline.csv",
        baseline_report,
        class_fields,
    )
    write_csv(
        OUTPUT_DIR / "classification_report_balanced.csv",
        balanced_report,
        class_fields,
    )
    write_csv(
        OUTPUT_DIR / "confusion_matrix_balanced.csv",
        confusion_csv_rows(balanced_matrix, mapping),
        ["true_class_id", "true_class_name_en", *[
            f"predicted_{class_id:02d}" for class_id in range(52)
        ]],
    )
    write_csv(
        OUTPUT_DIR / "per_class_comparison.csv",
        per_class,
        [
            "class_id", "class_name_vi", "class_name_en", "train_support",
            "ground_truth_support", "frequency_group", "baseline_recall",
            "balanced_recall", "recall_delta", "baseline_f1", "balanced_f1",
            "f1_delta", "baseline_precision", "balanced_precision",
        ],
    )
    write_csv(
        OUTPUT_DIR / "few_shot_group_metrics.csv",
        rare_groups,
        [
            "train_frequency_group", "train_samples_min", "train_samples_max",
            "class_count_in_group", "validation_classes_in_group",
            "mean_recall_baseline", "mean_recall_balanced",
            "mean_f1_baseline", "mean_f1_balanced",
        ],
    )

    baseline_pairs = get_confusions(baseline_matrix, mapping)
    balanced_pairs = get_confusions(balanced_matrix, mapping)
    baseline_pair_lookup = {
        (row["true_class_id"], row["predicted_class_id"]): row["count"]
        for row in baseline_pairs
    }
    top_confusions = [
        {
            **row,
            "baseline_count_same_pair": baseline_pair_lookup.get(
                (row["true_class_id"], row["predicted_class_id"]), 0
            ),
            "count_delta_balanced_minus_baseline": row["count"] - baseline_pair_lookup.get(
                (row["true_class_id"], row["predicted_class_id"]), 0
            ),
        }
        for row in balanced_pairs[:20]
    ]
    write_csv(
        OUTPUT_DIR / "top_confusions.csv",
        top_confusions,
        [
            "true_class_id", "true_class_name_en", "predicted_class_id",
            "predicted_class_name_en", "count", "baseline_count_same_pair",
            "count_delta_balanced_minus_baseline",
        ],
    )
    plot_confusion(balanced_matrix, OUTPUT_DIR / "confusion_matrix_balanced.png")
    plot_comparison(
        comparison, rare_groups, OUTPUT_DIR / "metrics_and_rare_class_comparison.png"
    )

    recommendation, rationale = choose_recommendation(
        baseline_metrics, balanced_metrics, rare_groups
    )
    improved_recall = [
        row for row in per_class
        if row["recall_delta"] != "N/A" and row["recall_delta"] > 0
    ]
    reduced_recall = [
        row for row in per_class
        if row["recall_delta"] != "N/A" and row["recall_delta"] < 0
    ]
    improved_f1 = [
        row for row in per_class
        if row["f1_delta"] != "N/A" and row["f1_delta"] > 0
    ]
    reduced_f1 = [
        row for row in per_class
        if row["f1_delta"] != "N/A" and row["f1_delta"] < 0
    ]

    def format_classes(rows: list[dict[str, Any]], metric: str) -> str:
        rows = sorted(rows, key=lambda row: -abs(float(row[f"{metric}_delta"])))
        return ", ".join(
            f"{row['class_id']} ({row['class_name_en']}, "
            f"{float(row[f'{metric}_delta']):+.3f})"
            for row in rows[:12]
        ) or "không có"

    report_lines = [
        "# Stage 6C.1 — Balanced SVM comparison",
        "",
        "- So sánh có kiểm soát trên cùng 4.755 train crops và 802 validation crops clean_v1; không chạy detection, HPO hoặc Candidate Generator.",
        "- Baseline là model Stage 6C đã lưu và được nạp lại; không huấn luyện lại baseline.",
        "- Chỉ fit thêm một cấu hình: `SVC(RBF, C=1, gamma=scale, class_weight='balanced')`.",
        "- Hai cấu hình dùng chung feature matrix RGB 32×32, INTER_AREA, float32 /255, flatten C-order (3072); không PCA.",
        "- Macro metrics tính trên 43 lớp có validation GT; 9 lớp vắng mặt ghi `N/A` trong classification reports.",
        "",
        "## Metrics trên cùng validation",
        "",
        "| Metric | Baseline | Balanced | Chênh lệch |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro-F1"),
        ("weighted_precision", "Weighted Precision"),
        ("weighted_recall", "Weighted Recall"),
        ("weighted_f1", "Weighted-F1"),
    ):
        report_lines.append(
            f"| {label} | {baseline_metrics[key]:.4f} | "
            f"{balanced_metrics[key]:.4f} | "
            f"{balanced_metrics[key]-baseline_metrics[key]:+.4f} |"
        )
    report_lines.extend([
        "",
        "## Thời gian",
        "",
        f"- Preprocessing chung thực hiện lần này: train {timing['train_preprocess_seconds']:.3f}s, validation {timing['val_preprocess_seconds']:.3f}s; cùng feature matrix được dùng để predict cả hai model và fit balanced.",
        f"- Training baseline (lịch sử từ Stage 6C metadata, không train lại): {baseline_metadata['training_seconds']:.3f}s.",
        f"- Training balanced (đo trong thí nghiệm): {balanced_fit_seconds:.3f}s.",
        f"- Inference baseline: {baseline_metrics['inference_seconds_total']:.3f}s / 802 crops ({baseline_metrics['inference_crops_per_second']:.1f} crops/s).",
        f"- Inference balanced: {balanced_metrics['inference_seconds_total']:.3f}s / 802 crops ({balanced_metrics['inference_crops_per_second']:.1f} crops/s).",
        "",
        "## Các lớp ít mẫu train",
        "",
        "Nhóm được xác định từ crop count train: <=10 (rất ít), 11–30 (ít), >30 (nhiều hơn). Bảng nhóm tính trung bình macro chỉ trên lớp trong nhóm có validation GT; lớp vắng GT không được gán điểm.",
        "",
        "| Nhóm train | Số lớp toàn bộ | Lớp có val GT | Recall baseline → balanced | F1 baseline → balanced |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in rare_groups:
        if row["validation_classes_in_group"]:
            recall_text = (
                f"{row['mean_recall_baseline']:.3f} → {row['mean_recall_balanced']:.3f}"
            )
            f1_text = f"{row['mean_f1_baseline']:.3f} → {row['mean_f1_balanced']:.3f}"
        else:
            recall_text = f1_text = "N/A"
        report_lines.append(
            f"| {row['train_frequency_group']} | {row['class_count_in_group']} | "
            f"{row['validation_classes_in_group']} | {recall_text} | {f1_text} |"
        )
    report_lines.extend([
        "",
        f"- Recall tăng ở {len(improved_recall)} lớp và giảm ở {len(reduced_recall)} lớp có validation GT.",
        f"- F1 tăng ở {len(improved_f1)} lớp và giảm ở {len(reduced_f1)} lớp có validation GT.",
        f"- Các lớp tăng recall rõ nhất: {format_classes(improved_recall, 'recall')}.",
        f"- Các lớp giảm recall rõ nhất: {format_classes(reduced_recall, 'recall')}.",
        f"- Các lớp tăng F1 rõ nhất: {format_classes(improved_f1, 'f1')}.",
        f"- Các lớp giảm F1 rõ nhất: {format_classes(reduced_f1, 'f1')}.",
        "",
        "## Top 20 nhầm lẫn của Balanced",
        "",
        "| True class | Predicted class | Balanced | Baseline cùng cặp |",
        "|---|---|---:|---:|",
    ])
    for row in top_confusions:
        report_lines.append(
            f"| {row['true_class_id']} — {row['true_class_name_en']} | "
            f"{row['predicted_class_id']} — {row['predicted_class_name_en']} | "
            f"{row['count']} | {row['baseline_count_same_pair']} |"
        )
    report_lines.extend([
        "",
        "## Quy tắc chọn mô hình và kết luận",
        "",
        "- Tiêu chí thực tiễn đã định trước trong script: chọn Balanced nếu Macro-F1 tăng ít nhất 0,02, recall trung bình nhóm <=30 train tăng, và Accuracy/Weighted-F1 không giảm quá 0,03; chọn Baseline nếu Macro-F1 hoặc recall nhóm ít mẫu không tăng; trường hợp còn lại là chưa đủ bằng chứng.",
        f"- **Kết luận: {recommendation}.** {rationale}",
        f"- Δ Accuracy={balanced_metrics['accuracy']-baseline_metrics['accuracy']:+.4f}; Δ Macro-F1={balanced_metrics['macro_f1']-baseline_metrics['macro_f1']:+.4f}; Δ Weighted-F1={balanced_metrics['weighted_f1']-baseline_metrics['weighted_f1']:+.4f}.",
        "- Đây là một validation split duy nhất; kết luận không phải kiểm định ý nghĩa thống kê và không thay thế đánh giá độc lập.",
        "",
        "## Tính toàn vẹn và model",
        "",
        "- Đã kiểm tra 4.755/802 crop theo manifest, class mapping từng lớp, integrity MD5, ảnh 64×64, không duplicate hash và không group overlap.",
        "- Không đọc test/unknown; không sửa clean dataset/candidate generator; không chạy detection.",
        f"- Baseline SHA-256: `{baseline_metadata['model_sha256']}`.",
        f"- Balanced SHA-256: `{balanced_hash}`.",
        "- Balanced model được load lại bằng `SVMClassifier(model_dir=...)`; prediction kiểm tra khớp model đang trong bộ nhớ.",
        "",
        "## Artifacts",
        "",
        "- `metrics_comparison.csv`, `classification_report_baseline.csv`, `classification_report_balanced.csv`.",
        "- `confusion_matrix_balanced.csv/png`, `top_confusions.csv`, `per_class_comparison.csv`, `few_shot_group_metrics.csv`.",
        "- `metrics_and_rare_class_comparison.png`, `stage6c1_report.md`.",
        f"- Model bundle: `{BALANCED_MODEL_DIR.relative_to(ROOT)}`.",
    ])
    (OUTPUT_DIR / "stage6c1_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return recommendation


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite experiment report directory: {OUTPUT_DIR}")
    if BALANCED_MODEL_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite balanced model directory: {BALANCED_MODEL_DIR}")

    baseline, baseline_metadata, saved_baseline_metrics = validate_baseline()
    data_rows, mapping, audit = load_and_audit_data()
    x_train, y_train, train_preprocess_seconds, train_manifest_hash = load_features(
        data_rows["train"], "train"
    )
    x_val, y_val, val_preprocess_seconds, val_manifest_hash = load_features(
        data_rows["val"], "val"
    )
    if x_train.shape != (EXPECTED_COUNTS["train"], 3072):
        raise ValueError(f"Unexpected train feature shape: {x_train.shape}")
    if x_val.shape != (EXPECTED_COUNTS["val"], 3072):
        raise ValueError(f"Unexpected validation feature shape: {x_val.shape}")
    if set(np.unique(y_train)) != CLASS_IDS or len(np.unique(y_val)) != EXPECTED_VALIDATION_CLASSES:
        raise ValueError("Clean train/validation label coverage mismatch.")
    if train_manifest_hash != baseline_metadata["training_scope"]["train_manifest_sha256"]:
        raise ValueError("Current clean train crop hash differs from Stage 6C baseline.")

    baseline_predict_start = time.perf_counter()
    baseline_predictions = np.asarray(baseline.model.predict(x_val), dtype=np.int64)
    baseline_inference_seconds = time.perf_counter() - baseline_predict_start
    baseline_metrics, baseline_matrix = metric_bundle(y_val, baseline_predictions)
    for key in baseline_metrics:
        expected_value = float(saved_baseline_metrics[key])
        if not np.isclose(baseline_metrics[key], expected_value, atol=1e-12):
            raise ValueError(
                f"Loaded baseline does not reproduce saved {key}: "
                f"{baseline_metrics[key]} != {expected_value}"
            )
    baseline_metrics.update({
        "inference_seconds_total": baseline_inference_seconds,
        "inference_seconds_per_crop": baseline_inference_seconds / len(y_val),
        "inference_crops_per_second": len(y_val) / baseline_inference_seconds,
    })

    balanced_model = SVC(
        kernel=BALANCED_PARAMS["kernel"],
        C=BALANCED_PARAMS["C"],
        gamma=BALANCED_PARAMS["gamma"],
        class_weight=BALANCED_PARAMS["class_weight"],
        probability=BALANCED_PARAMS["probability"],
        decision_function_shape=BALANCED_PARAMS["decision_function_shape"],
        cache_size=BALANCED_PARAMS["cache_size_mb"],
        random_state=BALANCED_PARAMS["random_state"],
    )
    fit_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        balanced_model.fit(x_train, y_train)
    balanced_fit_seconds = time.perf_counter() - fit_start
    fit_warnings = [str(item.message) for item in caught]
    if set(int(value) for value in balanced_model.classes_) != CLASS_IDS:
        raise RuntimeError("Balanced SVM did not retain all 52 class IDs.")

    balanced_predict_start = time.perf_counter()
    balanced_predictions = np.asarray(balanced_model.predict(x_val), dtype=np.int64)
    balanced_inference_seconds = time.perf_counter() - balanced_predict_start
    balanced_metrics, balanced_matrix = metric_bundle(y_val, balanced_predictions)
    balanced_metrics.update({
        "inference_seconds_total": balanced_inference_seconds,
        "inference_seconds_per_crop": balanced_inference_seconds / len(y_val),
        "inference_crops_per_second": len(y_val) / balanced_inference_seconds,
    })

    baseline_report = classification_rows(y_val, baseline_predictions, mapping)
    balanced_report = classification_rows(y_val, balanced_predictions, mapping)
    per_class, rare_groups = compare_few_shot(
        baseline_report, balanced_report, mapping
    )
    if int(baseline_matrix.sum()) != EXPECTED_COUNTS["val"] or int(balanced_matrix.sum()) != EXPECTED_COUNTS["val"]:
        raise RuntimeError("Confusion matrix support does not equal validation sample count.")
    if OUTPUT_DIR.exists() or BALANCED_MODEL_DIR.exists():
        raise FileExistsError("Output directory was created during the experiment.")

    BALANCED_MODEL_DIR.mkdir(parents=True)
    OUTPUT_DIR.mkdir(parents=True)
    model_path = BALANCED_MODEL_DIR / "svm_model.joblib"
    joblib.dump(balanced_model, model_path, compress=3)
    clean_mapping = json.loads(
        BASELINE_MAPPING_FILE.read_text(encoding="utf-8")
    )
    (BALANCED_MODEL_DIR / "class_mapping.json").write_text(
        json.dumps(clean_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    preprocessing = json.loads(
        BASELINE_PREPROCESSING_FILE.read_text(encoding="utf-8")
    )
    (BALANCED_MODEL_DIR / "preprocessing_config.json").write_text(
        json.dumps(preprocessing, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    balanced_hash = sha256_file(model_path)
    timing = {
        "train_preprocess_seconds": train_preprocess_seconds,
        "val_preprocess_seconds": val_preprocess_seconds,
    }
    metadata = {
        "artifact_type": "52_class_traffic_sign_classifier",
        "stage": "stage6c1",
        "dataset_version": "clean_v1",
        "model_version": "clean_v1_balanced",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_file": model_path.name,
        "model_sha256": balanced_hash,
        "model_parameters": BALANCED_PARAMS,
        "preprocessing": preprocessing,
        "training_scope": {
            **audit,
            "train_manifest_sha256": train_manifest_hash,
            "validation_manifest_sha256": val_manifest_hash,
            "validation_used_for_fit": False,
            "fit_warnings": fit_warnings,
        },
        "validation_metrics": balanced_metrics,
        "training_seconds": balanced_fit_seconds,
        "train_preprocessing_seconds": train_preprocess_seconds,
        "validation_preprocessing_seconds": val_preprocess_seconds,
        "baseline_model_sha256": baseline_metadata["model_sha256"],
        "baseline_was_retrained": False,
    }
    metadata_path = BALANCED_MODEL_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    reloaded = load_model(BALANCED_MODEL_DIR)
    sample = cv2.imread(str(data_rows["val"][0]["path"]), cv2.IMREAD_COLOR)
    if sample is None:
        raise OSError("Could not read validation crop for reload check.")
    reloaded_prediction = reloaded.predict(sample)
    expected_prediction = int(
        balanced_model.predict(
            preprocess_for_svm(sample, size=32, mode="rgb").reshape(1, -1)
        )[0]
    )
    if reloaded_prediction.class_id != expected_prediction:
        raise RuntimeError("Reloaded balanced model prediction mismatch.")
    if sha256_file(model_path) != balanced_hash:
        raise RuntimeError("Balanced model hash changed after reload.")
    metadata["reload_check"] = {
        "passed": True,
        "sample_class_id": reloaded_prediction.class_id,
        "prediction_matches_in_memory_model": True,
        "model_sha256_verified": True,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    config = {
        "dataset_version": "clean_v1",
        "train_samples": EXPECTED_COUNTS["train"],
        "validation_samples": EXPECTED_COUNTS["val"],
        "class_ids": list(range(52)),
        "model_parameters": BALANCED_PARAMS,
        "preprocessing": preprocessing,
        "train_manifest_sha256": train_manifest_hash,
        "validation_manifest_sha256": val_manifest_hash,
        "validation_used_for_fit": False,
        "test_accessed": False,
        "unknown_images_used": False,
    }
    (OUTPUT_DIR / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    recommendation = plot_and_write_report(
        baseline_metrics=baseline_metrics,
        balanced_metrics=balanced_metrics,
        baseline_report=baseline_report,
        balanced_report=balanced_report,
        baseline_matrix=baseline_matrix,
        balanced_matrix=balanced_matrix,
        per_class=per_class,
        rare_groups=rare_groups,
        mapping=mapping,
        timing=timing,
        baseline_metadata=baseline_metadata,
        balanced_hash=balanced_hash,
        balanced_fit_seconds=balanced_fit_seconds,
    )
    print(json.dumps({
        "baseline_metrics": baseline_metrics,
        "balanced_metrics": balanced_metrics,
        "training_seconds_balanced": balanced_fit_seconds,
        "training_preprocessing_seconds_shared": train_preprocess_seconds,
        "validation_preprocessing_seconds_shared": val_preprocess_seconds,
        "train_manifest_sha256": train_manifest_hash,
        "validation_manifest_sha256": val_manifest_hash,
        "balanced_model_sha256": balanced_hash,
        "reload_check": metadata["reload_check"],
        "recommendation": recommendation,
        "reports": str(OUTPUT_DIR),
        "model": str(BALANCED_MODEL_DIR),
        "test_accessed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

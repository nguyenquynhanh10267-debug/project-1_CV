"""Coarse hyperparameter search for Stage 6B using train-only fitting."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC, SVC
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traditional_ml.preprocessing import preprocess_for_svm


REPORT_DIR = ROOT / "reports" / "stage6b"
MODEL_DIR = ROOT / "models" / "svm" / "_legacy" / "stage6b_pre_clean"
INTEGRITY_FILE = REPORT_DIR / "crop_integrity.csv"
BASELINE_MODEL = MODEL_DIR / "svm_baseline_model.joblib"
BASELINE_METADATA = MODEL_DIR / "model_metadata.json"
CLASS_MAPPING_FILE = MODEL_DIR / "class_mapping.json"
PREPROCESSING_FILE = MODEL_DIR / "preprocessing_config.json"
RESULTS_FILE = REPORT_DIR / "svm_experiment_results.csv"
SELECTED_MODEL = MODEL_DIR / "svm_selected_model.joblib"
SELECTED_CONFIG = MODEL_DIR / "svm_selected_config.json"
SEARCH_METADATA = MODEL_DIR / "svm_search_metadata.json"
SEARCH_REPORT = REPORT_DIR / "svm_search_report.md"
EXPECTED_TRAIN = 5903
EXPECTED_VAL = 1005
CLASS_IDS = set(range(52))
SEED = 42

CONFIGURATIONS: list[dict[str, Any]] = [
    {
        "name": "rbf_c1_gamma_scale_balanced_baseline",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": "balanced",
        "model_type": "SVC",
        "use_saved_baseline": True,
    },
    {
        "name": "rbf_c0.1_gamma_scale_balanced",
        "kernel": "rbf",
        "C": 0.1,
        "gamma": "scale",
        "class_weight": "balanced",
        "model_type": "SVC",
    },
    {
        "name": "rbf_c10_gamma_scale_balanced",
        "kernel": "rbf",
        "C": 10.0,
        "gamma": "scale",
        "class_weight": "balanced",
        "model_type": "SVC",
    },
    {
        "name": "rbf_c100_gamma_scale_balanced",
        "kernel": "rbf",
        "C": 100.0,
        "gamma": "scale",
        "class_weight": "balanced",
        "model_type": "SVC",
    },
    {
        "name": "rbf_c1_gamma_0.001_balanced",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": 0.001,
        "class_weight": "balanced",
        "model_type": "SVC",
    },
    {
        "name": "rbf_c1_gamma_0.01_balanced",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": 0.01,
        "class_weight": "balanced",
        "model_type": "SVC",
    },
    {
        "name": "rbf_c1_gamma_0.1_balanced",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": 0.1,
        "class_weight": "balanced",
        "model_type": "SVC",
    },
    {
        "name": "linear_c1_balanced",
        "kernel": "linear",
        "C": 1.0,
        "gamma": "not_applicable",
        "class_weight": "balanced",
        "model_type": "LinearSVC",
    },
    {
        "name": "rbf_c1_gamma_scale_unweighted",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": None,
        "model_type": "SVC",
    },
]


def load_split_rows() -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    with INTEGRITY_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("crop_integrity.csv rỗng.") from exc
        indices = {name: index for index, name in enumerate(header)}
        required = {"split", "class_id", "actual_path", "manifest_entry", "readable", "md5"}
        missing = required - indices.keys()
        if missing:
            raise ValueError(f"crop_integrity.csv thiếu cột: {sorted(missing)}")
        for values in reader:
            split = values[indices["split"]]
            if split not in result:
                continue
            row = {name: values[index] for name, index in indices.items()}
            if row["manifest_entry"].casefold() != "true" or row["readable"].casefold() != "true":
                raise ValueError(f"Crop {split} không qua audit integrity: {row['actual_path']}")
            path = Path(row["actual_path"]).resolve(strict=True)
            expected_root = (
                ROOT / "data" / "processed" / "classification" / "64" / split
            ).resolve()
            if not path.is_relative_to(expected_root):
                raise ValueError(f"Crop {split} nằm ngoài thư mục được phép: {path}")
            result[split].append({
                "class_id": int(row["class_id"]),
                "path": path,
                "md5": row["md5"],
            })
    if len(result["train"]) != EXPECTED_TRAIN or len(result["val"]) != EXPECTED_VAL:
        raise ValueError(
            "Số crop không khớp audit: "
            f"train={len(result['train'])}, val={len(result['val'])}"
        )
    train_classes = {row["class_id"] for row in result["train"]}
    if train_classes != CLASS_IDS:
        raise ValueError("Train split không có đủ class ID 0..51.")
    if any(row["class_id"] not in CLASS_IDS for rows in result.values() for row in rows):
        raise ValueError("Crop manifest chứa class ID ngoài 0..51.")
    return result


def load_feature_matrix(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    started = time.perf_counter()
    features: list[np.ndarray] = []
    labels: list[int] = []
    source_hash = hashlib.sha256()
    for row in tqdm(rows, desc=f"Tiền xử lý {split} crops"):
        image = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(f"Crop {split} sai kích thước/không đọc được: {row['path']}")
        feature = preprocess_for_svm(image, size=32, mode="rgb")
        if feature.shape != (3072,):
            raise ValueError(f"Feature shape không hợp lệ: {feature.shape}")
        features.append(feature)
        labels.append(row["class_id"])
        source_hash.update(
            f"{row['class_id']},{row['path'].name},{row['md5']}\n".encode("utf-8")
        )
    return (
        np.stack(features).astype(np.float32, copy=False),
        np.asarray(labels, dtype=np.int64),
        time.perf_counter() - started,
        source_hash.hexdigest(),
    )


def evaluate_model(
    model: Any,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, float], float]:
    started = time.perf_counter()
    predictions = model.predict(x_val)
    prediction_seconds = time.perf_counter() - started
    labels_with_ground_truth = np.unique(y_val)
    macro = precision_recall_fscore_support(
        y_val,
        predictions,
        labels=labels_with_ground_truth,
        average="macro",
        zero_division=0,
    )
    weighted = precision_recall_fscore_support(
        y_val,
        predictions,
        labels=labels_with_ground_truth,
        average="weighted",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_val, predictions)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "validation_classes_with_ground_truth": int(len(labels_with_ground_truth)),
    }, prediction_seconds


def fit_configuration(config: dict[str, Any]) -> tuple[Any, float, list[str]]:
    if config["model_type"] == "LinearSVC":
        model = LinearSVC(
            C=config["C"],
            class_weight=config["class_weight"],
            random_state=SEED,
            dual="auto",
            max_iter=10000,
        )
    else:
        model = SVC(
            kernel=config["kernel"],
            C=config["C"],
            gamma=config["gamma"],
            class_weight=config["class_weight"],
            probability=False,
        )
    fit_started = time.perf_counter()
    fit_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(_X_TRAIN, _Y_TRAIN)
    fit_seconds = time.perf_counter() - fit_started
    fit_warnings.extend(str(item.message) for item in caught)
    if set(int(class_id) for class_id in model.classes_) != CLASS_IDS:
        raise RuntimeError(f"{config['name']} không giữ đủ 52 lớp sau fit.")
    return model, fit_seconds, fit_warnings


_X_TRAIN: np.ndarray
_Y_TRAIN: np.ndarray


def main() -> None:
    destinations = (
        RESULTS_FILE, SELECTED_MODEL, SELECTED_CONFIG, SEARCH_METADATA, SEARCH_REPORT,
    )
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Không ghi đè kết quả tối ưu Stage 6B đã có:\n" + "\n".join(existing)
        )
    for required in (
        INTEGRITY_FILE, BASELINE_MODEL, BASELINE_METADATA, CLASS_MAPPING_FILE,
        PREPROCESSING_FILE,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Thiếu artifact cần thiết: {required}")

    split_rows = load_split_rows()
    x_train, y_train, train_preprocess_seconds, train_hash = load_feature_matrix(
        split_rows["train"], "train"
    )
    x_val, y_val, val_preprocess_seconds, _ = load_feature_matrix(
        split_rows["val"], "val"
    )
    if x_train.shape != (EXPECTED_TRAIN, 3072) or x_val.shape != (EXPECTED_VAL, 3072):
        raise ValueError(f"Feature matrix sai kích thước: train={x_train.shape}, val={x_val.shape}")
    baseline_metadata = json.loads(BASELINE_METADATA.read_text(encoding="utf-8"))
    if baseline_metadata.get("training_manifest_sha256") != train_hash:
        raise ValueError("Train crop manifest/hash khác baseline Stage 6B.")
    mapping = json.loads(CLASS_MAPPING_FILE.read_text(encoding="utf-8"))
    if {int(item["class_id"]) for item in mapping.get("classes", [])} != CLASS_IDS:
        raise ValueError("Class mapping Stage 6B không có đủ class ID 0..51.")
    preprocessing = json.loads(PREPROCESSING_FILE.read_text(encoding="utf-8"))
    if preprocessing.get("name") != "rgb_32" or preprocessing.get("pca") is not False:
        raise ValueError("Preprocessing baseline không còn là RGB 32×32 Flatten không PCA.")

    global _X_TRAIN, _Y_TRAIN
    _X_TRAIN, _Y_TRAIN = x_train, y_train
    rows: list[dict[str, Any]] = []
    best_model: Any | None = None
    best_config: dict[str, Any] | None = None
    best_key: tuple[float, ...] | None = None
    search_started = time.perf_counter()

    for config in tqdm(CONFIGURATIONS, desc="Thử cấu hình SVM"):
        if config.get("use_saved_baseline"):
            model = joblib.load(BASELINE_MODEL)
            baseline_hash = hashlib.sha256(BASELINE_MODEL.read_bytes()).hexdigest()
            if baseline_hash != baseline_metadata.get("model_sha256"):
                raise ValueError("Hash model baseline không khớp metadata.")
            fit_seconds = float(baseline_metadata["training_seconds"])
            fit_warnings: list[str] = []
        else:
            model, fit_seconds, fit_warnings = fit_configuration(config)

        metrics, prediction_seconds = evaluate_model(model, x_val, y_val)
        result = {
            "configuration": config["name"],
            "model_type": config["model_type"],
            "kernel": config["kernel"],
            "C": config["C"],
            "gamma": config["gamma"],
            "class_weight": config["class_weight"] or "none",
            "train_samples": int(len(y_train)),
            "train_classes": int(len(np.unique(y_train))),
            "validation_samples": int(len(y_val)),
            "validation_classes_with_ground_truth": metrics[
                "validation_classes_with_ground_truth"
            ],
            **metrics,
            "fit_seconds": fit_seconds,
            "validation_prediction_seconds": prediction_seconds,
            "fit_warnings": " | ".join(fit_warnings),
        }
        rows.append(result)
        selection_key = (
            metrics["macro_f1"],
            metrics["macro_recall"],
            metrics["weighted_f1"],
            metrics["accuracy"],
            -fit_seconds,
            -prediction_seconds,
        )
        if best_key is None or selection_key > best_key:
            best_key = selection_key
            best_model = model
            best_config = config.copy()

    search_seconds = time.perf_counter() - search_started
    if best_model is None or best_config is None:
        raise RuntimeError("Không có cấu hình SVM nào hoàn tất.")
    results = pd.DataFrame(rows).sort_values(
        [
            "macro_f1", "macro_recall", "weighted_f1", "accuracy",
            "fit_seconds", "validation_prediction_seconds",
        ],
        ascending=[False, False, False, False, True, True],
    )
    results.to_csv(RESULTS_FILE, index=False, encoding="utf-8-sig")
    joblib.dump(best_model, SELECTED_MODEL, compress=3)
    selected_payload = {
        **{
            key: value for key, value in best_config.items()
            if key != "use_saved_baseline"
        },
        "selected_by": [
            "macro_f1", "macro_recall", "weighted_f1", "accuracy",
            "fit_seconds", "validation_prediction_seconds",
        ],
        "training_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "validation_classes_with_ground_truth": int(len(np.unique(y_val))),
    }
    SELECTED_CONFIG.write_text(
        json.dumps(selected_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    selected_hash = hashlib.sha256(SELECTED_MODEL.read_bytes()).hexdigest()
    summary = {
        "stage": "stage6b",
        "phase": "C_hyperparameter_search",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "search_type": "coarse",
        "configurations_completed": len(rows),
        "training_samples": int(len(y_train)),
        "training_classes": int(len(np.unique(y_train))),
        "validation_samples": int(len(y_val)),
        "validation_classes_with_ground_truth": int(len(np.unique(y_val))),
        "train_features_sha256": train_hash,
        "training_preprocessing_seconds": train_preprocess_seconds,
        "validation_preprocessing_seconds": val_preprocess_seconds,
        "search_seconds_excluding_feature_preprocessing": search_seconds,
        "validation_used_for_fit": False,
        "test_accessed": False,
        "selected_configuration": selected_payload,
        "selected_model_path": str(SELECTED_MODEL.relative_to(ROOT)),
        "selected_model_sha256": selected_hash,
    }
    SEARCH_METADATA.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    best_row = results.iloc[0]
    lines = [
        "# Stage 6B — Giai đoạn C: Coarse SVM hyperparameter search",
        "",
        "- Tất cả cấu hình fit bằng 5.903 train crops; 1.005 validation crops chỉ dùng để tính metric/chọn cấu hình.",
        "- Không đọc test, không dùng PCA/scaler, không thay preprocessing RGB 32×32 Flatten.",
        "- Macro metric tính trên 45 lớp có ground truth ở validation; lớp không có mẫu validation không tham gia macro.",
        "- Ranking: macro-F1 → macro recall → weighted-F1 → accuracy → fit time → validation prediction time.",
        "",
        "## Cấu hình tốt nhất trong coarse search",
        "",
        f"- Cấu hình: **{best_row['configuration']}** ({best_row['model_type']}).",
        f"- Validation macro-F1 **{best_row['macro_f1']:.4f}**, macro recall **{best_row['macro_recall']:.4f}**, weighted-F1 **{best_row['weighted_f1']:.4f}**, accuracy **{best_row['accuracy']:.4f}**.",
        f"- Thời gian fit **{best_row['fit_seconds']:.3f}s**; dự đoán validation **{best_row['validation_prediction_seconds']:.3f}s**.",
        "",
        "## Kết quả từng cấu hình",
        "",
        "| Cấu hình | Kernel | C | Gamma | Class weight | Macro-F1 | Macro recall | Weighted-F1 | Accuracy | Fit (s) | Predict val (s) |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.configuration} | {row.kernel} | {row.C:g} | {row.gamma} | "
            f"{row.class_weight} | {row.macro_f1:.4f} | {row.macro_recall:.4f} | "
            f"{row.weighted_f1:.4f} | {row.accuracy:.4f} | {row.fit_seconds:.3f} | "
            f"{row.validation_prediction_seconds:.3f} |"
        )
    lines.extend([
        "",
        "## Artifact",
        "",
        f"- Thí nghiệm: `{RESULTS_FILE.relative_to(ROOT)}`.",
        f"- Model được chọn tạm thời cho giai đoạn D: `{SELECTED_MODEL.relative_to(ROOT)}`.",
        f"- Cấu hình: `{SELECTED_CONFIG.relative_to(ROOT)}`.",
        "- Đây là lựa chọn dựa trên coarse search; chưa chạy phân tích classification đầy đủ, confusion matrix, end-to-end detection hoặc đóng gói model cuối.",
        "",
    ])
    SEARCH_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

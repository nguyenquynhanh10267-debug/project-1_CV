"""Evaluate the Stage 6B baseline and selected SVM on validation crops only."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traditional_ml.preprocessing import preprocess_for_svm


matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

REPORT_DIR = ROOT / "reports" / "stage6b"
MODEL_DIR = ROOT / "models" / "svm" / "_legacy" / "stage6b_pre_clean"
INTEGRITY_FILE = REPORT_DIR / "crop_integrity.csv"
MAPPING_FILE = MODEL_DIR / "class_mapping.json"
PREPROCESSING_FILE = MODEL_DIR / "preprocessing_config.json"
BASELINE_MODEL = MODEL_DIR / "svm_baseline_model.joblib"
BASELINE_METADATA = MODEL_DIR / "model_metadata.json"
SELECTED_MODEL = MODEL_DIR / "svm_selected_model.joblib"
SELECTED_CONFIG = MODEL_DIR / "svm_selected_config.json"
SEARCH_METADATA = MODEL_DIR / "svm_search_metadata.json"
METRICS_CSV = REPORT_DIR / "classification_metrics.csv"
REPORT_CSV = REPORT_DIR / "classification_report.csv"
PER_CLASS_CSV = REPORT_DIR / "per_class_metrics.csv"
CONFUSION_CSV = REPORT_DIR / "confusion_matrix.csv"
CONFUSION_PNG = REPORT_DIR / "confusion_matrix.png"
EVALUATION_JSON = REPORT_DIR / "classification_evaluation_metadata.json"
EVALUATION_MD = REPORT_DIR / "classification_evaluation_report.md"
N_CLASSES = 52
CLASS_IDS = list(range(N_CLASSES))
EXPECTED_VAL_CROPS = 1005
CONFIG_LABELS = {
    "baseline": "RBF C=1, gamma=scale (baseline)",
    "selected": "RBF C=10, gamma=scale (coarse-selected)",
}


def load_validation_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with INTEGRITY_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("crop_integrity.csv rỗng.") from exc
        indices = {name: index for index, name in enumerate(header)}
        required = {"split", "class_id", "actual_path", "manifest_entry", "readable"}
        missing = required - indices.keys()
        if missing:
            raise ValueError(f"crop_integrity.csv thiếu cột: {sorted(missing)}")
        for values in reader:
            if len(values) <= indices["split"] or values[indices["split"]] != "val":
                continue
            row = {name: values[index] for name, index in indices.items()}
            if row["manifest_entry"].casefold() != "true" or row["readable"].casefold() != "true":
                raise ValueError(f"Validation crop chưa qua audit: {row['actual_path']}")
            path = Path(row["actual_path"]).resolve(strict=True)
            allowed_root = (
                ROOT / "data" / "processed" / "classification" / "64" / "val"
            ).resolve()
            if not path.is_relative_to(allowed_root):
                raise ValueError(f"Validation crop nằm ngoài split val: {path}")
            class_id = int(row["class_id"])
            if class_id not in CLASS_IDS:
                raise ValueError(f"class_id validation không hợp lệ: {class_id}")
            rows.append({"class_id": class_id, "path": path})
    if len(rows) != EXPECTED_VAL_CROPS:
        raise ValueError(
            f"Số validation crop không khớp audit: {len(rows)} != {EXPECTED_VAL_CROPS}"
        )
    return rows


def load_validation_features(
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float]:
    started = time.perf_counter()
    features: list[np.ndarray] = []
    labels: list[int] = []
    for row in tqdm(rows, desc="Tiền xử lý validation crops"):
        image = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(f"Validation crop sai kích thước/không đọc được: {row['path']}")
        features.append(preprocess_for_svm(image, size=32, mode="rgb"))
        labels.append(row["class_id"])
    return (
        np.stack(features).astype(np.float32, copy=False),
        np.asarray(labels, dtype=np.int64),
        time.perf_counter() - started,
    )


def evaluate(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    predictions = model.predict(features)
    prediction_seconds = time.perf_counter() - started
    evaluated_classes = np.unique(labels)
    macro = precision_recall_fscore_support(
        labels,
        predictions,
        labels=evaluated_classes,
        average="macro",
        zero_division=0,
    )
    weighted = precision_recall_fscore_support(
        labels,
        predictions,
        labels=evaluated_classes,
        average="weighted",
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=CLASS_IDS)
    per_class = precision_recall_fscore_support(
        labels,
        predictions,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )
    support = np.bincount(labels, minlength=N_CLASSES)
    predicted_count = np.bincount(predictions.astype(int), minlength=N_CLASSES)
    report_rows = []
    for class_id in CLASS_IDS:
        has_ground_truth = support[class_id] > 0
        report_rows.append({
            "class_id": class_id,
            "precision": float(per_class[0][class_id]) if has_ground_truth else None,
            "recall": float(per_class[1][class_id]) if has_ground_truth else None,
            "f1_score": float(per_class[2][class_id]) if has_ground_truth else None,
            "support": int(support[class_id]),
            "predicted_count": int(predicted_count[class_id]),
            "metric_status": "available" if has_ground_truth else "N/A_no_validation_ground_truth",
        })
    summary = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "validation_samples": int(len(labels)),
        "validation_classes_with_ground_truth": int(len(evaluated_classes)),
        "validation_classes_without_ground_truth": int(N_CLASSES - len(evaluated_classes)),
        "prediction_seconds": prediction_seconds,
    }
    return matrix, {"summary": summary, "per_class": report_rows}


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str]) -> None:
    figure, axis = plt.subplots(figsize=(19, 17))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", aspect="auto")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Số crop")
    positions = np.arange(N_CLASSES)
    axis.set_xticks(positions)
    axis.set_yticks(positions)
    axis.set_xticklabels(class_names, rotation=90, fontsize=6)
    axis.set_yticklabels(class_names, fontsize=6)
    axis.set_xlabel("Nhãn dự đoán")
    axis.set_ylabel("Nhãn thực tế")
    axis.set_title("Confusion matrix validation — model SVM được chọn ở Stage 6B")
    figure.tight_layout()
    figure.savefig(CONFUSION_PNG, dpi=180)
    plt.close(figure)


def main() -> None:
    destinations = (
        METRICS_CSV,
        REPORT_CSV,
        PER_CLASS_CSV,
        CONFUSION_CSV,
        CONFUSION_PNG,
        EVALUATION_JSON,
        EVALUATION_MD,
    )
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Không ghi đè classification evaluation đã có:\n" + "\n".join(existing)
        )
    required = (
        INTEGRITY_FILE,
        MAPPING_FILE,
        PREPROCESSING_FILE,
        BASELINE_MODEL,
        BASELINE_METADATA,
        SELECTED_MODEL,
        SELECTED_CONFIG,
        SEARCH_METADATA,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu artifact cần thiết:\n" + "\n".join(missing))

    mapping = json.loads(MAPPING_FILE.read_text(encoding="utf-8"))
    classes = mapping.get("classes", [])
    if {int(item["class_id"]) for item in classes} != set(CLASS_IDS):
        raise ValueError("class_mapping.json không có đúng ID 0..51.")
    class_names = [
        next(
            item.get("name_vi") or item.get("name_en") or str(class_id)
            for item in classes
            if int(item["class_id"]) == class_id
        )
        for class_id in CLASS_IDS
    ]
    preprocessing = json.loads(PREPROCESSING_FILE.read_text(encoding="utf-8"))
    if (
        preprocessing.get("name") != "rgb_32"
        or preprocessing.get("size") != 32
        or preprocessing.get("mode") != "rgb"
        or preprocessing.get("pca") is not False
        or preprocessing.get("scaler") is not False
    ):
        raise ValueError("Preprocessing model không khớp RGB 32×32 Flatten không PCA/scaler.")
    baseline_meta = json.loads(BASELINE_METADATA.read_text(encoding="utf-8"))
    search_meta = json.loads(SEARCH_METADATA.read_text(encoding="utf-8"))
    selected_config = json.loads(SELECTED_CONFIG.read_text(encoding="utf-8"))
    if search_meta.get("validation_used_for_fit") is not False or search_meta.get("test_accessed") is not False:
        raise ValueError("Metadata search cho thấy phạm vi fit/access không hợp lệ.")

    models = {
        "baseline": joblib.load(BASELINE_MODEL),
        "selected": joblib.load(SELECTED_MODEL),
    }
    expected_hashes = {
        "baseline": baseline_meta.get("model_sha256"),
        "selected": search_meta.get("selected_model_sha256"),
    }
    model_hashes = {
        "baseline": hashlib.sha256(BASELINE_MODEL.read_bytes()).hexdigest(),
        "selected": hashlib.sha256(SELECTED_MODEL.read_bytes()).hexdigest(),
    }
    for name, model in models.items():
        if model_hashes[name] != expected_hashes[name]:
            raise ValueError(f"SHA-256 model {name} không khớp metadata.")
        if set(int(class_id) for class_id in model.classes_) != set(CLASS_IDS):
            raise ValueError(f"Model {name} không có đủ class ID 0..51.")
        if model.n_features_in_ != 3072:
            raise ValueError(f"Model {name} feature count không phải 3072.")

    val_rows = load_validation_rows()
    x_val, y_val, preprocessing_seconds = load_validation_features(val_rows)
    all_per_class: list[dict[str, Any]] = []
    matrices: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    evaluation_summaries: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        matrix, evaluated = evaluate(model, x_val, y_val)
        matrices[name] = matrix
        summary = evaluated["summary"]
        evaluation_summaries[name] = summary
        metric_rows.append({
            "configuration": name,
            "model_file": (
                BASELINE_MODEL.name if name == "baseline" else SELECTED_MODEL.name
            ),
            "model_sha256": model_hashes[name],
            **summary,
        })
        for class_row in evaluated["per_class"]:
            all_per_class.append({
                "configuration": name,
                **class_row,
            })

    baseline_matrix = matrices["baseline"]
    selected_matrix = matrices["selected"]
    if len(baseline_matrix) != N_CLASSES or len(selected_matrix) != N_CLASSES:
        raise RuntimeError("Confusion matrix không có đúng 52 hàng.")
    if int(selected_matrix.sum()) != EXPECTED_VAL_CROPS:
        raise RuntimeError("Confusion matrix selected không bao phủ đủ validation crops.")
    metrics_frame = pd.DataFrame(metric_rows)
    per_class_frame = pd.DataFrame(all_per_class)
    selected_per_class = per_class_frame[
        per_class_frame.configuration == "selected"
    ].drop(columns="configuration")
    report_frame = pd.DataFrame({
        "class_id": CLASS_IDS,
        "class_name": class_names,
    }).merge(selected_per_class, on="class_id", validate="one_to_one")
    confusion_frame = pd.DataFrame(
        selected_matrix,
        index=[f"true_{class_id}" for class_id in CLASS_IDS],
        columns=[f"pred_{class_id}" for class_id in CLASS_IDS],
    )
    metrics_frame.to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    report_frame.to_csv(REPORT_CSV, index=False, encoding="utf-8-sig")
    per_class_frame.to_csv(PER_CLASS_CSV, index=False, encoding="utf-8-sig")
    confusion_frame.to_csv(CONFUSION_CSV, index=True, encoding="utf-8-sig")
    plot_confusion_matrix(selected_matrix, class_names)

    selected_summary = evaluation_summaries["selected"]
    baseline_summary = evaluation_summaries["baseline"]
    result_metadata = {
        "stage": "stage6b",
        "phase": "D_classification_evaluation",
        "validation_samples": EXPECTED_VAL_CROPS,
        "validation_classes_with_ground_truth": int(len(np.unique(y_val))),
        "validation_classes_without_ground_truth": N_CLASSES - int(len(np.unique(y_val))),
        "validation_used_for_fit": False,
        "test_accessed": False,
        "retrained_models": False,
        "validation_preprocessing_seconds": preprocessing_seconds,
        "baseline": baseline_summary,
        "selected": selected_summary,
        "selected_config": selected_config,
        "selected_model_sha256": model_hashes["selected"],
        "confusion_matrix": {
            "rows": N_CLASSES,
            "columns": N_CLASSES,
            "sum": int(selected_matrix.sum()),
            "label_order": CLASS_IDS,
        },
        "metric_scope": (
            "Macro/weighted metrics average over classes with validation ground truth. "
            "Per-class metrics for classes without ground truth are N/A."
        ),
    }
    EVALUATION_JSON.write_text(
        json.dumps(result_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 6B — Giai đoạn D: Classification evaluation",
        "",
        "- Chỉ đánh giá trên 1.005 validation crops đã audit; không fit/retrain model.",
        "- Không truy cập test.",
        "- Macro/weighted metrics tính trên 45 lớp có ground truth validation; 7 lớp không có ground truth được ghi N/A ở per-class report.",
        "- Confusion matrix có đủ 52×52 lớp theo ID 0..51.",
        "",
        "## Baseline và coarse-selected model",
        "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted precision | Weighted recall | Weighted-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            f"| {CONFIG_LABELS[row['configuration']]} | {row['accuracy']:.4f} | "
            f"{row['macro_precision']:.4f} | {row['macro_recall']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['weighted_precision']:.4f} | "
            f"{row['weighted_recall']:.4f} | {row['weighted_f1']:.4f} |"
        )
    lines.extend([
        "",
        f"- Validation preprocessing: {preprocessing_seconds:.3f}s.",
        f"- Baseline model prediction: {baseline_summary['prediction_seconds']:.3f}s.",
        f"- Coarse-selected model prediction: {selected_summary['prediction_seconds']:.3f}s.",
        "",
        "## Artifact",
        "",
        f"- Metrics: `{METRICS_CSV.relative_to(ROOT)}`.",
        f"- Classification report của selected model: `{REPORT_CSV.relative_to(ROOT)}`.",
        f"- Per-class metrics cho baseline và selected: `{PER_CLASS_CSV.relative_to(ROOT)}`.",
        f"- Confusion matrix 52×52: `{CONFUSION_CSV.relative_to(ROOT)}`.",
        f"- Confusion matrix visualization: `{CONFUSION_PNG.relative_to(ROOT)}`.",
        "",
        "Model được chọn vẫn là kết quả coarse search (`{}`); chưa chạy end-to-end detection hoặc đóng gói model cuối.".format(
            selected_config.get("name", "unknown")
        ),
        "",
    ])
    EVALUATION_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result_metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

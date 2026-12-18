"""Train the Stage 6B baseline SVM from audited train crops only."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traditional_ml.preprocessing import preprocess_for_svm


AUDIT_DIR = ROOT / "reports" / "stage6b"
INTEGRITY_FILE = AUDIT_DIR / "crop_integrity.csv"
MAPPING_FILE = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
CROP_ROOT = ROOT / "data" / "processed" / "classification" / "64" / "train"
MODEL_DIR = ROOT / "models" / "svm" / "_legacy" / "stage6b_pre_clean"
MODEL_PATH = MODEL_DIR / "svm_baseline_model.joblib"
MAPPING_OUTPUT = MODEL_DIR / "class_mapping.json"
PREPROCESSING_OUTPUT = MODEL_DIR / "preprocessing_config.json"
METADATA_OUTPUT = MODEL_DIR / "model_metadata.json"
REPORT_OUTPUT = AUDIT_DIR / "baseline_training_report.md"
TRAINING_METADATA_OUTPUT = AUDIT_DIR / "baseline_training_metadata.json"

EXPECTED_TRAIN_CROPS = 5903
EXPECTED_CLASS_IDS = set(range(52))
PREPROCESSING = {
    "name": "rgb_32",
    "size": 32,
    "mode": "rgb",
    "input_color_order": "BGR",
    "resize_method": "INTER_AREA",
    "flatten_order": "C",
    "pixel_scaling": "float32 / 255.0",
    "blur": False,
    "clahe": False,
    "scaler": False,
    "pca": False,
    "feature_count": 3072,
    "background_class_id": None,
}
HYPERPARAMETERS = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "class_weight": "balanced",
    "probability": False,
}


def load_train_manifest_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with INTEGRITY_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("crop_integrity.csv rỗng.") from exc
        indices = {name: index for index, name in enumerate(header)}
        required = {
            "split", "class_id", "actual_path", "manifest_entry",
            "readable", "md5",
        }
        missing = required - indices.keys()
        if missing:
            raise ValueError(f"crop_integrity.csv thiếu cột: {sorted(missing)}")
        for values in reader:
            if len(values) <= indices["split"]:
                raise ValueError("crop_integrity.csv có dòng thiếu trường split.")
            if values[indices["split"]] != "train":
                continue
            row = {name: values[index] for name, index in indices.items()}
            if row["manifest_entry"].casefold() != "true":
                raise ValueError("Train crop không có entry trong crop manifest.")
            if row["readable"].casefold() != "true":
                raise ValueError(f"Train crop chưa qua integrity check: {row['actual_path']}")
            path = Path(row["actual_path"]).resolve(strict=True)
            if not path.is_relative_to(CROP_ROOT.resolve()):
                raise ValueError(f"Train crop nằm ngoài thư mục được phép: {path}")
            rows.append({
                "class_id": int(row["class_id"]),
                "path": path,
                "md5": row["md5"],
            })
    if len(rows) != EXPECTED_TRAIN_CROPS:
        raise ValueError(
            f"Số train crop không khớp audit: {len(rows)} != {EXPECTED_TRAIN_CROPS}"
        )
    labels = {row["class_id"] for row in rows}
    if labels != EXPECTED_CLASS_IDS:
        raise ValueError("Train crop phải chứa đủ class ID 0..51.")
    return rows


def load_class_mapping() -> list[dict[str, Any]]:
    mapping = pd.read_csv(
        MAPPING_FILE,
        encoding="utf-8-sig",
        usecols=["class_id", "name_vi", "name_en"],
    )
    mapping["class_id"] = pd.to_numeric(mapping["class_id"], errors="raise").astype(int)
    if set(mapping["class_id"]) != EXPECTED_CLASS_IDS or mapping["class_id"].duplicated().any():
        raise ValueError("Class mapping không có đúng class ID 0..51.")
    return [
        {
            "class_id": int(row.class_id),
            "name_vi": str(row.name_vi),
            "name_en": str(row.name_en),
        }
        for row in mapping.sort_values("class_id").itertuples(index=False)
    ]


def load_features(
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float, str]:
    started = time.perf_counter()
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    source_hash = hashlib.sha256()
    for row in tqdm(rows, desc="Tiền xử lý train crops"):
        image = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if image is None or image.shape != (64, 64, 3):
            raise OSError(
                f"Train crop không đọc được hoặc sai kích thước 64×64×3: {row['path']}"
            )
        feature = preprocess_for_svm(
            image,
            size=PREPROCESSING["size"],
            mode=PREPROCESSING["mode"],
            blur=PREPROCESSING["blur"],
            clahe=PREPROCESSING["clahe"],
        )
        if feature.shape != (PREPROCESSING["feature_count"],):
            raise ValueError(f"Feature shape không hợp lệ: {feature.shape}")
        vectors.append(feature)
        labels.append(row["class_id"])
        source_hash.update(
            f"{row['class_id']},{row['path'].name},{row['md5']}\n".encode("utf-8")
        )
    matrix = np.stack(vectors).astype(np.float32, copy=False)
    target = np.asarray(labels, dtype=np.int64)
    return matrix, target, time.perf_counter() - started, source_hash.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    destinations = (
        MODEL_DIR,
        MODEL_PATH,
        MAPPING_OUTPUT,
        PREPROCESSING_OUTPUT,
        METADATA_OUTPUT,
        REPORT_OUTPUT,
        TRAINING_METADATA_OUTPUT,
    )
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Không ghi đè artifact Stage 6B đã có:\n" + "\n".join(existing)
        )
    if not INTEGRITY_FILE.is_file():
        raise FileNotFoundError(f"Thiếu audit đầu vào: {INTEGRITY_FILE}")

    train_rows = load_train_manifest_rows()
    mapping = load_class_mapping()
    x_train, y_train, preprocessing_seconds, source_hash = load_features(train_rows)
    if x_train.shape != (EXPECTED_TRAIN_CROPS, PREPROCESSING["feature_count"]):
        raise ValueError(f"Ma trận train sai shape: {x_train.shape}")
    class_counts = pd.Series(y_train).value_counts().sort_index()
    if set(class_counts.index.astype(int)) != EXPECTED_CLASS_IDS:
        raise ValueError("Sau preprocessing thiếu class ID trong train.")

    model = SVC(**HYPERPARAMETERS)
    training_started = time.perf_counter()
    model.fit(x_train, y_train)
    training_seconds = time.perf_counter() - training_started
    if set(int(class_id) for class_id in model.classes_) != EXPECTED_CLASS_IDS:
        raise RuntimeError("Model sau fit không giữ đủ 52 lớp.")

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    training_metadata = {
        "stage": "stage6b",
        "phase": "B_baseline_training",
        "created_at": timestamp,
        "training_performed": True,
        "validation_used_for_fit": False,
        "test_accessed": False,
        "training_samples": int(len(y_train)),
        "training_classes": int(len(np.unique(y_train))),
        "training_manifest_sha256": source_hash,
        "preprocessing_seconds": preprocessing_seconds,
        "training_seconds": training_seconds,
        "hyperparameters": HYPERPARAMETERS,
        "preprocessing": PREPROCESSING,
    }

    MODEL_DIR.mkdir(parents=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    model_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    write_json(MAPPING_OUTPUT, {
        "classes": mapping,
        "background": None,
    })
    write_json(PREPROCESSING_OUTPUT, PREPROCESSING)
    write_json(METADATA_OUTPUT, {
        **training_metadata,
        "model_version": "stage6b_baseline",
        "model_file": MODEL_PATH.name,
        "model_sha256": model_sha256,
        "decision_score_is_probability": False,
    })
    write_json(TRAINING_METADATA_OUTPUT, {
        **training_metadata,
        "class_crop_counts": {
            str(int(class_id)): int(count)
            for class_id, count in class_counts.items()
        },
    })
    report_lines = [
        "# Stage 6B — Giai đoạn B: Baseline SVM toàn bộ train",
        "",
        "- Chỉ fit trên train crops hợp lệ theo crop audit; không mở validation/test.",
        "- Không huấn luyện lại hay ghi đè model pilot Stage 4.",
        "",
        "## Thiết lập",
        "",
        f"- Train samples: **{len(y_train):,}**; class: **{len(np.unique(y_train))}** (ID 0–51).",
        "- Preprocessing: BGR crop → RGB → resize 32×32 (`INTER_AREA`) → row-major Flatten → float32 [0,1].",
        "- SVM: RBF, C=1.0, gamma=scale, class_weight=balanced, không PCA/scaler.",
        "- Background: không được gán vào crop classification; model này có đúng 52 class biển.",
        f"- Hash tập train theo class/filename/MD5: `{source_hash}`.",
        "",
        "## Thời gian",
        "",
        f"- Preprocessing: {preprocessing_seconds:.3f} giây.",
        f"- Fit SVM: {training_seconds:.3f} giây.",
        "",
        "## Phân bố train",
        "",
        f"- Lớp ít nhất: {int(class_counts.min())} mẫu; lớp nhiều nhất: {int(class_counts.max())} mẫu.",
        "- Đếm từng class được lưu trong `baseline_training_metadata.json`.",
        "",
        "## Artifact",
        "",
        f"- Model: `{MODEL_PATH.relative_to(ROOT)}`.",
        f"- SHA-256 model: `{model_sha256}`.",
        f"- Mapping: `{MAPPING_OUTPUT.relative_to(ROOT)}`.",
        f"- Preprocessing: `{PREPROCESSING_OUTPUT.relative_to(ROOT)}`.",
        f"- Metadata: `{METADATA_OUTPUT.relative_to(ROOT)}`.",
        "",
        "Đây là baseline cố định để so sánh. Chưa dùng validation để lựa chọn hyperparameter; chưa chạy hyperparameter search hoặc end-to-end detection.",
    ]
    REPORT_OUTPUT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({
        **training_metadata,
        "model_path": str(MODEL_PATH),
        "model_sha256": model_sha256,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Pipeline Flatten + SVM và candidate detection với các chế độ pilot/full/final."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from tqdm import tqdm

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from image_processing import apply_gaussian_blur, find_candidates, preprocess_for_svm

SEED = 42
DEFAULT_TRAIN_IMAGES = 100
DEFAULT_VAL_IMAGES = 30
BACKGROUND_ID = 52
CLASSIFICATION_SIZE = 64
SPLITS = ("train", "val")
VARIANTS = (
    {"name": "gray_32", "size": 32, "mode": "gray", "blur": False, "clahe": False},
    {"name": "rgb_32", "size": 32, "mode": "rgb", "blur": False, "clahe": False},
    {"name": "gray_64", "size": 64, "mode": "gray", "blur": False, "clahe": False},
    {"name": "gray_32_blur", "size": 32, "mode": "gray", "blur": True, "clahe": False},
    {"name": "gray_32_clahe", "size": 32, "mode": "gray", "blur": False, "clahe": True},
)
SCALING_PCA_TRIALS = {
    "gray_32": ((False, False), (True, False), (True, True)),
    "rgb_32": ((False, False), (True, False), (True, True)),
    "gray_64": ((True, False), (True, True)),
    "gray_32_blur": ((True, False), (True, True)),
    "gray_32_clahe": ((True, False), (True, True)),
}

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy pipeline xử lý ảnh truyền thống.")
    parser.add_argument(
        "--mode",
        choices=("pilot", "full", "final"),
        default="pilot",
        help="Mặc định chỉ chạy pilot; full/final phải được gọi rõ ràng.",
    )
    parser.add_argument("--train-images", type=int, default=DEFAULT_TRAIN_IMAGES)
    parser.add_argument("--val-images", type=int, default=DEFAULT_VAL_IMAGES)
    parser.add_argument("--force", action="store_true", help="Ghi đè đầu ra của đúng profile đã chọn.")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def configure_logging(output_dir: Path, mode: str) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"flatten_v2.{mode}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def paths_for(mode: str) -> dict[str, Path]:
    return {
        "crop_manifest": ROOT / "reports" / "preprocessing" / "tables" / "classification_manifest.csv",
        "split_manifest": ROOT / "data" / "processed" / "metadata" / "split_manifest.csv",
        "annotations": ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv",
        "class_mapping": ROOT / "data" / "processed" / "metadata" / "class_mapping.csv",
        "classification": ROOT / "data" / "processed" / "classification",
        "detection_images": ROOT / "data" / "processed" / "detection" / "images",
        "flatten": ROOT / "data" / "processed" / "flatten_v2" / mode,
        "interim": ROOT / "data" / "interim" / "classical_cv" / "flatten_v2" / mode,
        "figures": ROOT / "reports" / "classical_cv" / "flatten_v2" / mode / "figures",
        "manual_review": ROOT / "reports" / "classical_cv" / "flatten_v2" / mode / "manual_review",
        "models": ROOT / "models" / "svm" / "_legacy" / (f"stage4_{mode}" if mode == "pilot" else mode),
        "status": ROOT / "reports" / "classical_cv" / "flatten_v2" / mode / "run_summary.json",
        "pilot_status": ROOT / "reports" / "classical_cv" / "flatten_v2" / "pilot_status.json",
        "full_status": ROOT / "reports" / "classical_cv" / "flatten_v2" / "full_status.json",
        "test_access": ROOT / "reports" / "classical_cv" / "flatten_v2" / "final_test_access.json",
    }


def check_mode_access(mode: str, paths: dict[str, Path]) -> None:
    if mode == "full":
        if not paths["pilot_status"].is_file():
            raise RuntimeError("FULL bị chặn: cần hoàn thành PILOT không lỗi trước.")
        pilot = json.loads(paths["pilot_status"].read_text(encoding="utf-8"))
        if not pilot.get("completed") or pilot.get("errors", 1) != 0:
            raise RuntimeError("FULL bị chặn: PILOT chưa hoàn tất hoặc còn lỗi.")
    elif mode == "final":
        if not paths["full_status"].is_file():
            raise RuntimeError("FINAL bị chặn: cần hoàn thành FULL trước.")
        full = json.loads(paths["full_status"].read_text(encoding="utf-8"))
        if not full.get("completed") or full.get("errors", 1) != 0:
            raise RuntimeError("FINAL bị chặn: FULL chưa hoàn tất hoặc còn lỗi.")
        if paths["test_access"].exists():
            raise RuntimeError("FINAL bị chặn: test đã được truy cập; không được đánh giá lại.")


def load_split_manifest(paths: dict[str, Path], include_test: bool = False) -> pd.DataFrame:
    manifest = pd.read_csv(paths["split_manifest"], encoding="utf-8-sig")
    allowed = ["train", "val", "test"] if include_test else ["train", "val"]
    result = manifest[manifest["split"].isin(allowed)].copy()
    if not include_test:
        groups = result.groupby("group_id")["split"].nunique()
        if (groups > 1).any():
            raise AssertionError("Group leakage giữa train và validation.")
    return result


def load_class_mapping(paths: dict[str, Path]) -> pd.DataFrame:
    mapping = pd.read_csv(
        paths["class_mapping"], encoding="utf-8-sig",
        usecols=["class_id", "name_vi", "name_en"],
    )
    ids = set(pd.to_numeric(mapping["class_id"], errors="raise").astype(int))
    if ids != set(range(52)):
        raise ValueError("Class mapping phải có đúng các ID 0..51 trước khi dùng background ID 52.")
    mapping["class_id"] = pd.to_numeric(mapping["class_id"], errors="raise").astype(int)
    return mapping


def load_annotations(
    paths: dict[str, Path],
    split_manifest: pd.DataFrame,
    include_test: bool = False,
) -> pd.DataFrame:
    filename_to_split = dict(zip(split_manifest["filename"], split_manifest["split"]))
    columns = ["filename", "class_id", "xmin", "ymin", "xmax", "ymax", "img_w", "img_h"]
    rows: list[dict[str, Any]] = []
    with paths["annotations"].open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"Annotations thiếu cột: {sorted(set(columns) - set(reader.fieldnames or []))}")
        for row in reader:
            filename = row["filename"]
            split = filename_to_split.get(filename)
            if split is None or (not include_test and split == "test"):
                continue
            # Chỉ chuyển đổi nhãn/toạ độ sau khi xác nhận ảnh thuộc split được phép.
            rows.append({
                "filename": filename,
                "class_id": int(row["class_id"]),
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
                "img_w": int(row["img_w"]),
                "img_h": int(row["img_h"]),
                "split": split,
            })
    annotations = pd.DataFrame(rows, columns=columns + ["split"])
    annotations["class_id"] = pd.to_numeric(annotations["class_id"], errors="raise").astype(int)
    return annotations


def load_crop_manifest(
    paths: dict[str, Path],
    source_names: dict[str, set[str]] | None = None,
    splits: tuple[str, ...] = SPLITS,
) -> pd.DataFrame:
    collected: list[dict[str, Any]] = []
    wanted = ["crop_path", "split", "class_id", "source_image", "group_id", "bbox"]
    with paths["crop_manifest"].open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(wanted).issubset(reader.fieldnames or []):
            raise ValueError(f"Classification manifest thiếu cột: {sorted(set(wanted) - set(reader.fieldnames or []))}")
        for row in reader:
            split = row["split"]
            # Không giải mã nhãn hoặc đường dẫn của test trong pilot/full.
            if split not in splits:
                continue
            if source_names is not None and row["source_image"] not in source_names.get(split, set()):
                continue
            old_path = row["crop_path"].replace("\\", "/").casefold()
            if "/classification/64/" not in old_path:
                continue
            collected.append({column: row[column] for column in wanted})
    result = pd.DataFrame(collected, columns=wanted)
    result["class_id"] = pd.to_numeric(result["class_id"], errors="raise").astype(int)
    return result


def reconstruct_crop_path(row: pd.Series, paths: dict[str, Path]) -> Path:
    crop_name = Path(str(row["crop_path"]).replace("\\", "/")).name
    class_dir = f"{int(row['class_id']):02d}"
    return paths["classification"] / "64" / str(row["split"]) / class_dir / crop_name


def choose_representative_images(
    split_manifest: pd.DataFrame,
    annotations: pd.DataFrame,
    split: str,
    limit: int,
    seed: int,
    image_dir: Path,
) -> list[str]:
    available = [
        filename for filename in split_manifest.loc[split_manifest["split"] == split, "filename"].astype(str)
        if (image_dir / split / filename).is_file()
    ]
    if limit >= len(available):
        return available
    if limit <= 0:
        raise ValueError("Số ảnh cần chọn phải lớn hơn 0.")

    labels = annotations[annotations["split"] == split].groupby("filename")["class_id"].apply(
        lambda values: set(map(int, values))
    ).to_dict()
    class_frequency = Counter(
        int(class_id) for class_id in annotations.loc[annotations["split"] == split, "class_id"]
    )
    rng = random.Random(seed)
    tie_values = {filename: rng.random() for filename in available}
    remaining = set(available)
    selected: list[str] = []
    covered: set[int] = set()
    while remaining and len(selected) < limit:
        def image_score(filename: str) -> tuple[float, float, str]:
            unseen = labels.get(filename, set()) - covered
            rare_score = sum(1.0 / max(class_frequency[class_id], 1) for class_id in unseen)
            return (rare_score, tie_values[filename], filename)

        candidate = max(remaining, key=image_score)
        selected.append(candidate)
        covered.update(labels.get(candidate, set()))
        remaining.remove(candidate)
    return selected


def make_crop_records(
    manifest: pd.DataFrame, paths: dict[str, Path], errors: list[dict[str, str]]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    manifest_rows: list[dict[str, Any]] = []
    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="Kiểm tra crop"):
        series = pd.Series(row._asdict())
        crop_path = reconstruct_crop_path(series, paths)
        if not crop_path.is_file():
            errors.append({"file": str(crop_path), "stage": "load_crop", "error": "Không tìm thấy crop."})
            continue
        record = {
            "path": crop_path,
            "split": str(series["split"]),
            "class_id": int(series["class_id"]),
            "source_image": str(series["source_image"]),
            "group_id": str(series["group_id"]),
            "crop_name": crop_path.name,
            "bbox": str(series["bbox"]),
        }
        records[record["split"]].append(record)
        manifest_rows.append({
            "image_path": crop_path.relative_to(ROOT).as_posix(),
            "class_id": record["class_id"],
            "split": record["split"],
            "original_image_id": record["source_image"],
            "group_id": record["group_id"],
            "preprocessing_config": "pending_best_validation_config",
        })
    return records, manifest_rows


def extract_features(
    records: list[dict[str, Any]],
    variant: dict[str, Any],
    errors: list[dict[str, str]],
    description: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    kept: list[dict[str, Any]] = []
    for record in tqdm(records, desc=description):
        image = cv2.imread(str(record["path"]), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            errors.append({"file": str(record["path"]), "stage": "read_crop", "error": "cv2.imread thất bại."})
            continue
        try:
            vector = preprocess_for_svm(
                image, size=int(variant["size"]), mode=str(variant["mode"]),
                blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
            )
            features.append(vector)
            labels.append(int(record["class_id"]))
            kept.append(record)
        except (ValueError, cv2.error) as exc:
            errors.append({"file": str(record["path"]), "stage": "preprocess_crop", "error": str(exc)})
    if not features:
        return np.empty((0, int(variant["size"]) ** 2)), np.empty((0,), dtype=np.int64), []
    return np.vstack(features).astype(np.float32), np.asarray(labels, dtype=np.int64), kept


def fit_evaluate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    use_pca: bool,
    use_scaler: bool,
    kernel: str = "linear",
) -> tuple[dict[str, Any], StandardScaler | None, PCA | None, Any]:
    scaler: StandardScaler | None = StandardScaler() if use_scaler else None
    started = time.perf_counter()
    train_scaled = scaler.fit_transform(x_train) if scaler is not None else x_train
    val_scaled = scaler.transform(x_val) if scaler is not None else x_val
    pca: PCA | None = None
    if use_pca:
        pca = PCA(n_components=0.95, svd_solver="auto", random_state=SEED)
        train_scaled = pca.fit_transform(train_scaled)
        val_scaled = pca.transform(val_scaled)
    feature_time = time.perf_counter() - started

    if kernel == "rbf":
        model = SVC(kernel="rbf", class_weight="balanced", C=1.0)
    else:
        model = LinearSVC(
            class_weight="balanced", random_state=SEED, dual="auto",
            max_iter=1000, tol=1e-3,
        )
    train_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_scaled, y_train)
    train_seconds = time.perf_counter() - train_start
    convergence_warnings = sum(
        issubclass(item.category, ConvergenceWarning) for item in fit_warnings
    )
    predict_start = time.perf_counter()
    prediction = model.predict(val_scaled)
    predict_seconds = time.perf_counter() - predict_start
    scores = {
        "accuracy": float(accuracy_score(y_val, prediction)),
        "macro_f1": float(f1_score(y_val, prediction, average="macro", zero_division=0)),
        "feature_seconds": feature_time,
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "input_dimensions": int(x_train.shape[1]),
        "output_dimensions": int(train_scaled.shape[1]),
        "pca_components": int(pca.n_components_) if pca is not None else 0,
        "convergence_warnings": convergence_warnings,
        "converged": convergence_warnings == 0,
    }
    return scores, scaler, pca, model


def save_run_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def iou_xywh(box_a: dict[str, float], box_b: dict[str, float]) -> float:
    left = max(box_a["x"], box_b["x"])
    top = max(box_a["y"], box_b["y"])
    right = min(box_a["x"] + box_a["w"], box_b["x"] + box_b["w"])
    bottom = min(box_a["y"] + box_a["h"], box_b["y"] + box_b["h"])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = box_a["w"] * box_a["h"] + box_b["w"] * box_b["h"] - intersection
    return intersection / union if union > 0 else 0.0


def xyxy_to_xywh(row: pd.Series) -> dict[str, float]:
    return {
        "x": float(row["xmin"]), "y": float(row["ymin"]),
        "w": float(row["xmax"] - row["xmin"]), "h": float(row["ymax"] - row["ymin"]),
        "class_id": int(row["class_id"]),
    }


def crop_box(image: np.ndarray, box: dict[str, float]) -> np.ndarray | None:
    height, width = image.shape[:2]
    x1 = max(0, int(round(box["x"])))
    y1 = max(0, int(round(box["y"])))
    x2 = min(width, int(round(box["x"] + box["w"])))
    y2 = min(height, int(round(box["y"] + box["h"])))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def classify_region(
    crop: np.ndarray,
    model: Any,
    scaler: StandardScaler | None,
    pca: PCA | None,
    variant: dict[str, Any],
) -> tuple[int, float]:
    """Phân loại một vùng; điểm trả về là decision score, không phải xác suất."""
    features = preprocess_for_svm(
        crop, size=int(variant["size"]), mode=str(variant["mode"]),
        blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
    ).reshape(1, -1)
    return predict_feature_batch(features, model, scaler, pca)[0]


def preprocess_regions_batch(
    crops: list[np.ndarray | None],
    variant: dict[str, Any],
) -> tuple[np.ndarray, list[int]]:
    """Tiền xử lý crop hợp lệ và trả chỉ số để khôi phục đúng thứ tự đầu vào."""
    features: list[np.ndarray] = []
    indices: list[int] = []
    for index, crop in enumerate(crops):
        if crop is None or crop.size == 0:
            continue
        try:
            vector = preprocess_for_svm(
                crop, size=int(variant["size"]), mode=str(variant["mode"]),
                blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
            )
        except (ValueError, cv2.error):
            continue
        features.append(vector)
        indices.append(index)
    feature_array = (
        np.vstack(features).astype(np.float32)
        if features else np.empty((0, int(variant["size"]) ** 2 * (3 if variant["mode"] == "rgb" else 1)), dtype=np.float32)
    )
    return feature_array, indices


def predict_feature_batch(
    features: np.ndarray,
    model: Any,
    scaler: StandardScaler | None,
    pca: PCA | None,
) -> list[tuple[int, float]]:
    """Áp dụng cùng scaler/PCA và decision_function cho một hoặc nhiều crop."""
    if features.shape[0] == 0:
        return []
    transformed = transform_feature_batch(features, scaler, pca)
    scores = model.decision_function(transformed)
    return decode_decision_scores(scores, model.classes_)


def transform_feature_batch(
    features: np.ndarray,
    scaler: StandardScaler | None,
    pca: PCA | None,
) -> np.ndarray:
    """Áp dụng scaler và PCA theo đúng thứ tự của inference hiện tại."""
    if scaler is not None:
        features = scaler.transform(features)
    if pca is not None:
        features = pca.transform(features)
    return features


def decode_decision_scores(
    scores: np.ndarray,
    classes: np.ndarray,
) -> list[tuple[int, float]]:
    """Chuyển decision_function thành nhãn/score theo logic argmax hiện tại."""
    if scores.ndim == 1:
        return [
            (int(classes[0]), float(score))
            for score in scores
        ]
    return [
        (int(classes[int(np.argmax(row))]), float(np.max(row)))
        for row in scores
    ]


def classify_regions_batch(
    crops: list[np.ndarray | None],
    model: Any,
    scaler: StandardScaler | None,
    pca: PCA | None,
    variant: dict[str, Any],
) -> list[tuple[int, float] | None]:
    """Phân loại theo batch, giữ một kết quả cho mỗi vị trí crop đầu vào."""
    features, indices = preprocess_regions_batch(crops, variant)
    predictions = predict_feature_batch(features, model, scaler, pca)
    output: list[tuple[int, float] | None] = [None] * len(crops)
    for index, prediction in zip(indices, predictions):
        output[index] = prediction
    return output


def load_hsv_thresholds() -> tuple[dict[str, Any], str]:
    path = ROOT / "models" / "svm" / "_legacy" / "pilot" / "hsv_thresholds.yaml"
    if path.is_file():
        with path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        thresholds = config.get("thresholds", config)
        if isinstance(thresholds, dict) and {"red", "blue", "yellow"}.issubset(thresholds):
            return thresholds, path.relative_to(ROOT).as_posix()
    return {
        "red": {"h_ranges": [[0, 10], [160, 180]], "s_min": 60, "v_min": 50},
        "blue": {"h_ranges": [[100, 130]], "s_min": 60, "v_min": 50},
        "yellow": {"h_ranges": [[15, 35]], "s_min": 60, "v_min": 50},
    }, "ngưỡng HSV mặc định"


def read_source_image(image_dir: Path, split: str, filename: str) -> np.ndarray:
    path = image_dir / split / filename
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise OSError(f"Không đọc được ảnh: {path}")
    return image


def draw_box(image: np.ndarray, box: dict[str, Any], color: tuple[int, int, int], label: str | None = None) -> None:
    x, y = int(box["x"]), int(box["y"])
    x2, y2 = x + int(box["w"]), y + int(box["h"])
    cv2.rectangle(image, (x, y), (x2, y2), color, 2)
    if label:
        cv2.putText(image, label, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    paths = paths_for(args.mode)
    check_mode_access(args.mode, paths)

    if args.mode == "final":
        return run_final(args, paths)
    if args.train_images <= 0 or args.val_images <= 0:
        raise ValueError("--train-images và --val-images phải lớn hơn 0.")

    output_roots = [paths[k] for k in ("flatten", "interim", "figures", "manual_review", "models")]
    existing = [path for path in output_roots if path.exists() and any(path.iterdir())]
    if existing and not args.force:
        raise FileExistsError(
            "Đầu ra profile đã tồn tại; dùng --force để thay thế đúng profile này: "
            + ", ".join(str(path) for path in existing)
        )
    for path in output_roots:
        path.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(paths["interim"], args.mode)
    start_time = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    errors: list[dict[str, str]] = []
    logger.info("Bắt đầu profile=%s; test không được nạp trong pilot/full.", args.mode)

    class_mapping = load_class_mapping(paths)
    class_mapping.to_csv(paths["flatten"] / "class_mapping.csv", index=False, encoding="utf-8-sig")
    split_manifest = load_split_manifest(paths)
    annotations = load_annotations(paths, split_manifest)
    if args.mode == "pilot":
        limits = {"train": args.train_images, "val": args.val_images}
    else:
        limits = {
            split: int((split_manifest["split"] == split).sum())
            for split in SPLITS
        }
    selected_names = {
        split: set(choose_representative_images(
            split_manifest, annotations, split, limits[split], args.seed, paths["detection_images"]
        ))
        for split in SPLITS
    }
    if len(selected_names["train"]) != limits["train"] or len(selected_names["val"]) != limits["val"]:
        raise RuntimeError("Số ảnh có thể chọn nhỏ hơn giới hạn yêu cầu.")
    selected_manifest = split_manifest[
        split_manifest.apply(lambda row: row["filename"] in selected_names[row["split"]], axis=1)
    ].copy()
    selected_annotations = annotations[annotations["filename"].isin(
        selected_manifest["filename"]
    )].copy()
    crop_manifest = load_crop_manifest(paths, selected_names)
    if crop_manifest.empty:
        raise RuntimeError("Không có crop train/val phù hợp với danh sách ảnh đã chọn.")
    crop_records, manifest_rows = make_crop_records(crop_manifest, paths, errors)
    train_records, val_records = crop_records["train"], crop_records["val"]
    if len(train_records) < 2 or not val_records:
        raise RuntimeError("Thiếu crop train hoặc validation sau khi kiểm tra file.")
    train_groups = set(selected_manifest.loc[selected_manifest["split"] == "train", "group_id"])
    val_groups = set(selected_manifest.loc[selected_manifest["split"] == "val", "group_id"])
    if train_groups & val_groups:
        raise AssertionError("Có group_id xuất hiện ở cả train và validation.")

    pd.DataFrame(manifest_rows).to_csv(
        paths["flatten"] / "manifest.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([
        {"split": split, "filename": name}
        for split, names in selected_names.items() for name in sorted(names)
    ]).to_csv(paths["flatten"] / "selected_source_images.csv", index=False, encoding="utf-8-sig")

    comparison_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    variant_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for variant in VARIANTS:
        feature_start = time.perf_counter()
        x_train, y_train, _ = extract_features(train_records, variant, errors, f"Đặc trưng {variant['name']} train")
        x_val, y_val, _ = extract_features(val_records, variant, errors, f"Đặc trưng {variant['name']} val")
        extraction_seconds = time.perf_counter() - feature_start
        if not len(x_train) or not len(x_val):
            continue
        variant_data[variant["name"]] = (x_train, y_train, x_val, y_val)
        for use_scaler, use_pca in SCALING_PCA_TRIALS[variant["name"]]:
            try:
                metrics, scaler, pca, model = fit_evaluate(
                    x_train, y_train, x_val, y_val,
                    use_pca=use_pca, use_scaler=use_scaler,
                )
                row = {
                    "variant": variant["name"], "size": variant["size"], "mode": variant["mode"],
                    "blur": variant["blur"], "clahe": variant["clahe"],
                    "scaler": use_scaler, "pca": use_pca, "kernel": "linear",
                    "feature_extraction_seconds": extraction_seconds, **metrics,
                }
                comparison_rows.append(row)
                if (
                    best is None
                    or (row["converged"] and not best["row"]["converged"])
                    or (
                        row["converged"] == best["row"]["converged"]
                        and (row["macro_f1"], row["accuracy"])
                        > (best["row"]["macro_f1"], best["row"]["accuracy"])
                    )
                ):
                    best = {"row": row, "variant": variant, "scaler": scaler, "pca": pca, "model": model}
            except (ValueError, MemoryError) as exc:
                errors.append({"file": variant["name"], "stage": "model_comparison", "error": str(exc)})
                logger.exception(
                    "Bỏ cấu hình %s scaler=%s PCA=%s",
                    variant["name"], use_scaler, use_pca,
                )

    if best is None:
        raise RuntimeError("Không huấn luyện được cấu hình LinearSVC nào.")

    best_data = variant_data[best["variant"]["name"]]
    try:
        rbf_metrics, rbf_scaler, rbf_pca, rbf_model = fit_evaluate(
            best_data[0], best_data[1], best_data[2], best_data[3],
            use_pca=bool(best["row"]["pca"]),
            use_scaler=bool(best["row"]["scaler"]),
            kernel="rbf",
        )
        rbf_row = {
            "variant": best["variant"]["name"], "size": best["variant"]["size"],
            "mode": best["variant"]["mode"], "blur": best["variant"]["blur"],
            "clahe": best["variant"]["clahe"], "scaler": best["row"]["scaler"],
            "pca": best["row"]["pca"], "kernel": "rbf", **rbf_metrics,
        }
        comparison_rows.append(rbf_row)
        if (
            (rbf_row["converged"] and not best["row"]["converged"])
            or (
                rbf_row["converged"] == best["row"]["converged"]
                and (rbf_row["macro_f1"], rbf_row["accuracy"])
                > (best["row"]["macro_f1"], best["row"]["accuracy"])
            )
        ):
            best = {
                "row": rbf_row, "variant": best["variant"], "scaler": rbf_scaler,
                "pca": rbf_pca, "model": rbf_model,
            }
    except (ValueError, MemoryError) as exc:
        errors.append({"file": best["variant"]["name"], "stage": "rbf_comparison", "error": str(exc)})

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    )
    comparison.to_csv(paths["interim"] / "preprocessing_comparison.csv", index=False, encoding="utf-8-sig")
    np.save(paths["flatten"] / "X_train.npy", best_data[0])
    np.save(paths["flatten"] / "y_train.npy", best_data[1])
    np.save(paths["flatten"] / "X_val.npy", best_data[2])
    np.save(paths["flatten"] / "y_val.npy", best_data[3])

    best_config = {
        **best["variant"],
        "scaler": bool(best["row"]["scaler"]),
        "pca": bool(best["row"]["pca"]),
        "kernel": str(best["row"]["kernel"]),
        "background_class_id": BACKGROUND_ID,
        "validation_macro_f1": best["row"]["macro_f1"],
    }
    if best["scaler"] is not None:
        joblib.dump(best["scaler"], paths["models"] / "scaler.joblib")
    if best["pca"] is not None:
        joblib.dump(best["pca"], paths["models"] / "pca.joblib")
    joblib.dump(best["model"], paths["models"] / "svm.joblib")
    save_run_json(paths["models"] / "selected_config.json", best_config)
    for row in manifest_rows:
        row["preprocessing_config"] = json.dumps(best_config, ensure_ascii=False)
    pd.DataFrame(manifest_rows).to_csv(
        paths["flatten"] / "manifest.csv", index=False, encoding="utf-8-sig"
    )
    plot_comparison(comparison, paths["figures"] / "preprocessing_comparison.png")
    plot_preprocessing_examples(train_records, best["variant"], paths["figures"])
    plot_pca_components(best["pca"], best["variant"], paths["figures"] / "pca_components.png")

    image_stats = collect_image_stats(
        selected_manifest, selected_annotations, paths["detection_images"], errors
    )
    plot_class_means(train_records, best["variant"], paths["figures"] / "class_mean_crops.png")
    hsv_thresholds, hsv_source = load_hsv_thresholds()
    render_processing_examples(
        image_stats, selected_annotations, paths, hsv_thresholds, errors
    )
    render_threshold_examples(image_stats, paths, errors)

    candidate_results, candidate_records, review_rows = run_candidate_experiment(
        selected_manifest, selected_annotations, paths, hsv_thresholds,
        {
            **best["variant"],
            "pca": bool(best_config["pca"]),
            "scaler": bool(best_config["scaler"]),
            "kernel": best_config["kernel"],
        },
        args.seed, errors,
    )
    candidate_results.to_csv(
        paths["interim"] / "candidate_evaluation.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(candidate_records).to_csv(
        paths["interim"] / "candidate_training_samples.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(review_rows).to_csv(
        paths["manual_review"] / "unmatched_candidates.csv", index=False, encoding="utf-8-sig"
    )
    plot_candidate_results(candidate_results, paths["figures"] / "candidate_evaluation.png")

    errors_frame = pd.DataFrame(errors, columns=["file", "stage", "error"])
    errors_frame.to_csv(paths["interim"] / "errors.csv", index=False, encoding="utf-8-sig")
    duration = time.perf_counter() - start_time
    convergence_warning_count = int(sum(
        int(row.get("convergence_warnings", 0)) for row in comparison_rows
    ))
    selected_images = {
        split: len(selected_names[split]) for split in SPLITS
    }
    processed_images = {
        split: sum(item["split"] == split for item in image_stats.values())
        for split in SPLITS
    }
    summary = {
        "mode": args.mode,
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_seconds": round(duration, 3),
        "images_processed": processed_images,
        "images_selected": selected_images,
        "unique_images_processed": sum(processed_images.values()),
        "classification_crops_processed": {
            "train": len(train_records), "val": len(val_records),
        },
        "best_validation_config": best_config,
        "hsv_threshold_source": hsv_source,
        "errors": len(errors),
        "convergence_warnings": convergence_warning_count,
        "test_accessed": False,
    }
    save_run_json(paths["status"], summary)
    write_summary_report(summary, comparison, candidate_results, paths)
    if args.mode == "pilot":
        save_run_json(paths["pilot_status"], {
            "completed": len(errors) == 0,
            "errors": len(errors),
            "convergence_warnings": convergence_warning_count,
            "started_at": started_at,
            "finished_at": summary["finished_at"],
            "images_processed": processed_images,
        })
    if args.mode == "full":
        save_run_json(paths["full_status"], {
            "completed": len(errors) == 0,
            "errors": len(errors),
            "convergence_warnings": convergence_warning_count,
            "started_at": started_at,
            "finished_at": summary["finished_at"],
            "images_processed": processed_images,
            "best_validation_config": best_config,
        })
    logger.info(
        "Hoàn thành mode=%s | train=%d val=%d | lỗi=%d | thời gian=%.1fs",
        args.mode, processed_images["train"], processed_images["val"], len(errors), duration,
    )
    return 0 if not errors else 1


def run_final(args: argparse.Namespace, paths: dict[str, Path]) -> int:
    """Đánh giá một lần trên test bằng cấu hình đã chọn trên validation."""
    access_started = datetime.now().astimezone().isoformat(timespec="seconds")
    save_run_json(paths["test_access"], {
        "explicit_mode": "final",
        "test_access_started_at": access_started,
        "test_accessed": True,
        "rerun_allowed": False,
    })
    for key in ("flatten", "interim", "figures", "models"):
        paths[key].mkdir(parents=True, exist_ok=True)
    logger = configure_logging(paths["interim"], "final")
    started = time.perf_counter()
    errors: list[dict[str, str]] = []
    full_status = json.loads(paths["full_status"].read_text(encoding="utf-8"))
    variant = full_status["best_validation_config"]
    split_manifest = load_split_manifest(paths, include_test=True)
    source_names = {
        split: set(split_manifest.loc[split_manifest["split"] == split, "filename"].astype(str))
        for split in ("train", "val", "test")
    }

    # Từ điểm này mới nạp crop test vì chế độ final được gọi rõ ràng.
    crop_manifest = load_crop_manifest(
        paths, source_names, splits=("train", "val", "test")
    )
    crop_records, manifest_rows = make_crop_records(crop_manifest, paths, errors)
    train_records = crop_records["train"] + crop_records["val"]
    test_records = crop_records["test"]
    if len(train_records) < 2 or not test_records:
        raise RuntimeError("FINAL thiếu crop train/val hoặc test sau khi kiểm tra file.")

    train_x, train_y, _ = extract_features(train_records, variant, errors, "FINAL: đặc trưng train+val")
    test_x, test_y, _ = extract_features(test_records, variant, errors, "FINAL: đặc trưng test")
    if not len(train_x) or not len(test_x):
        raise RuntimeError("FINAL không tạo được đủ đặc trưng.")
    scaler: StandardScaler | None = StandardScaler() if variant.get("scaler", True) else None
    train_scaled = scaler.fit_transform(train_x) if scaler is not None else train_x
    test_scaled = scaler.transform(test_x) if scaler is not None else test_x
    pca: PCA | None = None
    if variant.get("pca"):
        pca = PCA(n_components=0.95, svd_solver="auto", random_state=args.seed)
        train_scaled = pca.fit_transform(train_scaled)
        test_scaled = pca.transform(test_scaled)
    if variant.get("kernel") == "rbf":
        model = SVC(kernel="rbf", class_weight="balanced", C=1.0)
    else:
        model = LinearSVC(
            class_weight="balanced", random_state=args.seed, dual="auto",
            max_iter=1000, tol=1e-3,
        )
    model.fit(train_scaled, train_y)
    prediction = model.predict(test_scaled)
    accuracy = float(accuracy_score(test_y, prediction))
    macro_f1 = float(f1_score(test_y, prediction, average="macro", zero_division=0))
    np.save(paths["flatten"] / "X_test.npy", test_x)
    np.save(paths["flatten"] / "y_test.npy", test_y)
    pd.DataFrame(manifest_rows).to_csv(
        paths["flatten"] / "manifest.csv", index=False, encoding="utf-8-sig"
    )
    joblib.dump(model, paths["models"] / "svm_final.joblib")
    if scaler is not None:
        joblib.dump(scaler, paths["models"] / "scaler_final.joblib")
    if pca is not None:
        joblib.dump(pca, paths["models"] / "pca_final.joblib")
    summary = {
        "mode": "final",
        "started_at": access_started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_seconds": round(time.perf_counter() - started, 3),
        "test_accessed": True,
        "train_val_crops": len(train_records),
        "test_crops": len(test_records),
        "test_source_images": len(set(row["source_image"] for row in test_records)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "errors": len(errors),
        "config_selected_on_validation": variant,
    }
    save_run_json(paths["status"], summary)
    pd.DataFrame(errors, columns=["file", "stage", "error"]).to_csv(
        paths["interim"] / "errors.csv", index=False, encoding="utf-8-sig"
    )
    save_run_json(paths["interim"] / "final_evaluation.json", summary)
    logger.warning(
        "FINAL test access complete: test_crops=%d accuracy=%.4f macro_f1=%.4f",
        len(test_records), accuracy, macro_f1,
    )
    return 0 if not errors else 1


def plot_comparison(comparison: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(12, 6))
    labels = comparison["variant"] + " / " + comparison["kernel"] + " / PCA=" + comparison["pca"].astype(str)
    axis.barh(labels, comparison["macro_f1"], color="#3b82a0")
    axis.set_xlabel("Macro-F1 trên validation")
    axis.set_title("So sánh tiền xử lý Flatten + SVM")
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_preprocessing_examples(
    records: list[dict[str, Any]], variant: dict[str, Any], figures: Path
) -> None:
    samples = records[:8]
    if not samples:
        return
    figure, axes = plt.subplots(len(samples), 2, figsize=(7, 2.2 * len(samples)))
    if len(samples) == 1:
        axes = np.asarray([axes])
    for index, record in enumerate(samples):
        image = cv2.imread(str(record["path"]))
        if image is None:
            continue
        processed = preprocess_for_svm(
            image, size=int(variant["size"]), mode=str(variant["mode"]),
            blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
        )
        if variant["mode"] == "gray":
            display = processed.reshape(variant["size"], variant["size"])
            axes[index, 1].imshow(display, cmap="gray", vmin=0, vmax=1)
        else:
            display = processed.reshape(variant["size"], variant["size"], 3)
            axes[index, 1].imshow(display)
        axes[index, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[index, 0].set_title("Ảnh crop gốc")
        axes[index, 1].set_title(f"Sau xử lý: {variant['name']}")
        for axis in axes[index]:
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(figures / "crop_preprocessing_examples.png", dpi=150)
    plt.close(figure)


def plot_pca_components(pca: PCA | None, variant: dict[str, Any], output: Path) -> None:
    if pca is None or len(pca.components_) < 16:
        return
    size = int(variant["size"])
    channels = 3 if variant["mode"] == "rgb" else 1
    figure, axes = plt.subplots(4, 4, figsize=(8, 8))
    for index, axis in enumerate(axes.flat):
        component = pca.components_[index]
        if channels == 3:
            image = component.reshape(size, size, 3)
        else:
            image = component.reshape(size, size)
        axis.imshow(image, cmap=None if channels == 3 else "coolwarm")
        axis.set_title(f"Thành phần {index + 1}")
        axis.axis("off")
    figure.suptitle("16 thành phần PCA đầu tiên")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_class_means(records: list[dict[str, Any]], variant: dict[str, Any], output: Path) -> None:
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    for record in records:
        if len(grouped) >= 6 and record["class_id"] not in grouped:
            continue
        if len(grouped[record["class_id"]]) >= 20:
            continue
        image = cv2.imread(str(record["path"]))
        if image is None:
            continue
        vector = preprocess_for_svm(
            image, size=int(variant["size"]), mode=str(variant["mode"]),
            blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
        )
        grouped[record["class_id"]].append(vector)
    if not grouped:
        return
    figure, axes = plt.subplots(1, len(grouped), figsize=(3 * len(grouped), 3))
    axes = np.atleast_1d(axes)
    for axis, (class_id, vectors) in zip(axes, grouped.items()):
        average = np.mean(vectors, axis=0)
        if variant["mode"] == "gray":
            axis.imshow(average.reshape(variant["size"], variant["size"]), cmap="gray", vmin=0, vmax=1)
        else:
            axis.imshow(average.reshape(variant["size"], variant["size"], 3))
        axis.set_title(f"Lớp {class_id}\ntrung bình {len(vectors)} crop")
        axis.axis("off")
    figure.suptitle("Ảnh trung bình của một số lớp train")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def collect_image_stats(
    selected_manifest: pd.DataFrame,
    annotations: pd.DataFrame,
    image_dir: Path,
    errors: list[dict[str, str]],
) -> dict[tuple[str, str], dict[str, Any]]:
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for row in tqdm(selected_manifest.itertuples(index=False), total=len(selected_manifest), desc="Đọc ảnh nguồn"):
        split = str(row.split)
        filename = str(row.filename)
        try:
            image = read_source_image(image_dir, split, filename)
        except OSError as exc:
            errors.append({"file": filename, "stage": "read_source_image", "error": str(exc)})
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = annotations[
            (annotations["filename"] == filename) & (annotations["split"] == split)
        ]
        stats[(split, filename)] = {
            "image": image,
            "brightness": float(gray.mean()),
            "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "bbox_count": len(boxes),
            "split": split,
            "filename": filename,
        }
    return stats


def render_processing_examples(
    stats: dict[tuple[str, str], dict[str, Any]],
    annotations: pd.DataFrame,
    paths: dict[str, Path],
    thresholds: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    train_stats = [value for value in stats.values() if value["split"] == "train"]
    if not train_stats:
        return
    choices = [
        max(train_stats, key=lambda item: item["brightness"]),
        min(train_stats, key=lambda item: item["brightness"]),
        max(train_stats, key=lambda item: item["bbox_count"]),
        min(train_stats, key=lambda item: item["blur_score"]),
        train_stats[len(train_stats) // 2],
    ]
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in choices:
        if item["filename"] not in seen:
            chosen.append(item)
            seen.add(item["filename"])
    for item in chosen:
        image = item["image"]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masks: dict[str, np.ndarray] = {}
        for color, params in thresholds.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in params.get("h_ranges", []):
                mask |= cv2.inRange(
                    hsv,
                    np.array([int(low), int(params.get("s_min", 50)), int(params.get("v_min", 50))]),
                    np.array([int(high), 255, 255]),
                )
            masks[color] = mask
        merged = np.zeros_like(next(iter(masks.values())))
        for mask in masks.values():
            merged |= mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        morphology = cv2.morphologyEx(
            cv2.morphologyEx(merged, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel
        )
        edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 60, 160)
        contours, _ = cv2.findContours(morphology, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_image = image.copy()
        cv2.drawContours(contour_image, contours, -1, (0, 255, 255), 1)
        candidate_image = image.copy()
        for proposal in find_candidates(image, thresholds):
            draw_box(candidate_image, proposal, (0, 255, 0))
        panels = [
            ("Ảnh gốc", cv2.cvtColor(image, cv2.COLOR_BGR2RGB), None),
            ("HSV", hsv, None),
            ("Mask đỏ", masks.get("red", merged), "gray"),
            ("Mask xanh", masks.get("blue", merged), "gray"),
            ("Mask vàng", masks.get("yellow", merged), "gray"),
            ("Gaussian Blur", cv2.cvtColor(apply_gaussian_blur(image), cv2.COLOR_BGR2RGB), None),
            ("Opening / Closing", morphology, "gray"),
            ("Canny", edges, "gray"),
            ("Contour", cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB), None),
            ("Candidate boxes", cv2.cvtColor(candidate_image, cv2.COLOR_BGR2RGB), None),
        ]
        figure, axes = plt.subplots(2, 5, figsize=(18, 8))
        for axis, (title, panel, cmap) in zip(axes.flat, panels):
            axis.imshow(panel, cmap=cmap)
            axis.set_title(title)
            axis.axis("off")
        figure.suptitle(f"Minh họa xử lý ảnh: {item['filename']} (train)")
        figure.tight_layout()
        figure.savefig(paths["figures"] / f"processing_{Path(item['filename']).stem}.png", dpi=150)
        plt.close(figure)


def render_threshold_examples(
    stats: dict[tuple[str, str], dict[str, Any]],
    paths: dict[str, Path],
    errors: list[dict[str, str]],
) -> None:
    train_stats = [item for item in stats.values() if item["split"] == "train"]
    if len(train_stats) < 2:
        return
    dark = min(train_stats, key=lambda item: item["brightness"])
    bright = max(train_stats, key=lambda item: item["brightness"])
    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    for row, item in enumerate((dark, bright)):
        gray = cv2.cvtColor(item["image"], cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5
        )
        axes[row, 0].imshow(cv2.cvtColor(item["image"], cv2.COLOR_BGR2RGB))
        axes[row, 1].imshow(otsu, cmap="gray")
        axes[row, 2].imshow(adaptive, cmap="gray")
        axes[row, 0].set_title(f"{'Tối' if row == 0 else 'Sáng'}: ảnh gốc")
        axes[row, 1].set_title("Otsu")
        axes[row, 2].set_title("Adaptive")
        for axis in axes[row]:
            axis.axis("off")
    figure.suptitle("So sánh ngưỡng Otsu và Adaptive Thresholding")
    figure.tight_layout()
    figure.savefig(paths["figures"] / "thresholding_examples.png", dpi=150)
    plt.close(figure)


def generate_jitter_boxes(box: dict[str, float], rng: random.Random) -> list[dict[str, float]]:
    scale = rng.uniform(0.90, 1.12)
    shift_x = rng.uniform(-0.05, 0.05) * box["w"]
    shift_y = rng.uniform(-0.05, 0.05) * box["h"]
    width, height = box["w"] * scale, box["h"] * scale
    center_x = box["x"] + box["w"] / 2 + shift_x
    center_y = box["y"] + box["h"] / 2 + shift_y
    return [{
        "x": center_x - width / 2, "y": center_y - height / 2,
        "w": width, "h": height, "class_id": int(box["class_id"]),
    }]


def make_random_background_crops(
    image: np.ndarray,
    boxes: list[dict[str, float]],
    filename: str,
    rng: random.Random,
    count: int = 3,
) -> list[tuple[np.ndarray, dict[str, Any]]]:
    height, width = image.shape[:2]
    crops: list[tuple[np.ndarray, dict[str, Any]]] = []
    for _ in range(count * 10):
        if len(crops) >= count:
            break
        crop_w = rng.randint(max(12, width // 30), max(16, width // 8))
        crop_h = rng.randint(max(12, height // 30), max(16, height // 8))
        if crop_w >= width or crop_h >= height:
            continue
        x = rng.randint(0, width - crop_w)
        y = rng.randint(0, height - crop_h)
        candidate = {"x": x, "y": y, "w": crop_w, "h": crop_h}
        if any(iou_xywh(candidate, box) > 0.01 for box in boxes):
            continue
        crop = crop_box(image, candidate)
        if crop is not None:
            crops.append((crop, {
                "filename": filename, "class_id": BACKGROUND_ID,
                "source": "random_background", "iou": 0.0,
                "x": x, "y": y, "w": crop_w, "h": crop_h,
            }))
    return crops


def train_candidate_classifier(
    train_samples: list[tuple[np.ndarray, dict[str, Any]]],
    variant: dict[str, Any],
    seed: int,
) -> tuple[Any, StandardScaler, PCA | None, list[dict[str, Any]]]:
    if len(train_samples) < 2:
        raise RuntimeError("Không đủ candidate crop để huấn luyện detector SVM.")
    vectors = np.vstack([
        preprocess_for_svm(
            crop, size=int(variant["size"]), mode=str(variant["mode"]),
            blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
        )
        for crop, _ in train_samples
    ]).astype(np.float32)
    labels = np.asarray([int(row["class_id"]) for _, row in train_samples], dtype=np.int64)
    if len(np.unique(labels)) < 2:
        raise RuntimeError("Candidate train chỉ có một lớp.")
    scaler: StandardScaler | None = StandardScaler() if variant.get("scaler", True) else None
    if scaler is not None:
        vectors = scaler.fit_transform(vectors)
    pca: PCA | None = None
    if variant.get("pca"):
        pca = PCA(n_components=0.95, svd_solver="auto", random_state=seed)
        vectors = pca.fit_transform(vectors)
    if variant.get("kernel") == "rbf":
        model = SVC(kernel="rbf", class_weight="balanced", C=1.0)
    else:
        model = LinearSVC(
            class_weight="balanced", random_state=seed, dual="auto",
            max_iter=1000, tol=1e-3,
        )
    model.fit(vectors, labels)
    return model, scaler, pca, [
        {"filename": row["filename"], "class_id": row["class_id"], "source": row["source"],
         "iou": row["iou"], "x": row["x"], "y": row["y"], "w": row["w"], "h": row["h"]}
        for _, row in train_samples
    ]


def run_candidate_experiment(
    selected_manifest: pd.DataFrame,
    annotations: pd.DataFrame,
    paths: dict[str, Path],
    thresholds: dict[str, Any],
    variant: dict[str, Any],
    seed: int,
    errors: list[dict[str, str]],
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    train_samples: list[tuple[np.ndarray, dict[str, Any]]] = []
    review_rows: list[dict[str, Any]] = []
    split_groups: dict[str, list[str]] = {
        split: selected_manifest.loc[selected_manifest["split"] == split, "filename"].astype(str).tolist()
        for split in SPLITS
    }
    for filename in tqdm(split_groups["train"], desc="Tạo candidate crop train"):
        try:
            image = read_source_image(paths["detection_images"], "train", filename)
        except OSError as exc:
            errors.append({"file": filename, "stage": "candidate_train", "error": str(exc)})
            continue
        gt_rows = annotations[
            (annotations["filename"] == filename) & (annotations["split"] == "train")
        ]
        gt_boxes = [xyxy_to_xywh(row) for _, row in gt_rows.iterrows()]
        for box in gt_boxes:
            for source, sample_box in [("ground_truth", box), *[
                ("jittered_ground_truth", jitter)
                for jitter in generate_jitter_boxes(box, rng)
            ]]:
                crop = crop_box(image, sample_box)
                if crop is not None:
                    train_samples.append((crop, {
                        "filename": filename, "class_id": int(box["class_id"]),
                        "source": source, "iou": iou_xywh(box, sample_box),
                        "x": sample_box["x"], "y": sample_box["y"],
                        "w": sample_box["w"], "h": sample_box["h"],
                    }))
        try:
            proposals = find_candidates(image, thresholds)
        except (cv2.error, ValueError) as exc:
            errors.append({"file": filename, "stage": "candidate_train_proposals", "error": str(exc)})
            continue
        for proposal in proposals:
            overlaps = [(iou_xywh(proposal, box), int(box["class_id"])) for box in gt_boxes]
            max_iou, matched_class = max(overlaps, default=(0.0, BACKGROUND_ID))
            crop = crop_box(image, proposal)
            if crop is None:
                continue
            if max_iou >= 0.5:
                train_samples.append((crop, {
                    "filename": filename, "class_id": matched_class,
                    "source": "matched_candidate", "iou": max_iou,
                    **{key: proposal[key] for key in ("x", "y", "w", "h")},
                }))
            elif 0.1 <= max_iou < 0.5:
                review_rows.append({
                    "filename": filename, "split": "train", "max_iou": max_iou,
                    "nearest_class_id": matched_class, "proposal": json.dumps(proposal),
                    "review_status": "uncertain_candidate_not_used_as_negative",
                })
            elif len(train_samples) < 100000:
                train_samples.append((crop, {
                    "filename": filename, "class_id": BACKGROUND_ID,
                    "source": "negative_candidate", "iou": max_iou,
                    **{key: proposal[key] for key in ("x", "y", "w", "h")},
                }))
        for crop, row in make_random_background_crops(image, gt_boxes, filename, rng, count=3):
            train_samples.append((crop, row))

    positives = [sample for sample in train_samples if sample[1]["class_id"] != BACKGROUND_ID]
    negatives = [sample for sample in train_samples if sample[1]["class_id"] == BACKGROUND_ID]
    max_negatives = max(1, len(positives) // 2)
    if len(negatives) > max_negatives:
        rng.shuffle(negatives)
        negatives = negatives[:max_negatives]
    train_samples = positives + negatives
    model, scaler, pca, candidate_records = train_candidate_classifier(
        train_samples, variant, seed
    )
    joblib.dump(model, paths["models"] / "candidate_svm.joblib")
    if scaler is not None:
        joblib.dump(scaler, paths["models"] / "candidate_scaler.joblib")
    if pca is not None:
        joblib.dump(pca, paths["models"] / "candidate_pca.joblib")
    save_run_json(paths["models"] / "candidate_config.json", {
        "preprocessing": variant, "background_class_id": BACKGROUND_ID,
        "background_to_sign_ratio": len(negatives) / max(len(positives), 1),
        "decision_score_is_probability": False,
    })

    result_rows: list[dict[str, Any]] = []
    for filename in tqdm(split_groups["val"], desc="Đánh giá candidate validation"):
        started = time.perf_counter()
        try:
            image = read_source_image(paths["detection_images"], "val", filename)
        except OSError as exc:
            errors.append({"file": filename, "stage": "candidate_val", "error": str(exc)})
            continue
        gt_rows = annotations[
            (annotations["filename"] == filename) & (annotations["split"] == "val")
        ]
        gt_boxes = [xyxy_to_xywh(row) for _, row in gt_rows.iterrows()]
        try:
            proposals = find_candidates(image, thresholds)
        except (cv2.error, ValueError) as exc:
            errors.append({"file": filename, "stage": "candidate_val_proposals", "error": str(exc)})
            continue
        matched_gt: set[int] = set()
        true_positive = 0
        for proposal in sorted(proposals, key=lambda item: item["score"], reverse=True):
            options = [(iou_xywh(proposal, box), idx) for idx, box in enumerate(gt_boxes) if idx not in matched_gt]
            best_iou, gt_index = max(options, default=(0.0, -1))
            if best_iou >= 0.5:
                true_positive += 1
                matched_gt.add(gt_index)
        candidate_recall = len(matched_gt) / len(gt_boxes) if gt_boxes else float("nan")
        candidate_precision = true_positive / len(proposals) if proposals else 0.0

        class_true_positive = 0
        class_matched: set[int] = set()
        for proposal in proposals:
            crop = crop_box(image, proposal)
            if crop is None:
                continue
            try:
                class_id, decision_score = classify_region(crop, model, scaler, pca, variant)
                proposal["predicted_class"] = class_id
                proposal["decision_score"] = decision_score
            except (ValueError, cv2.error) as exc:
                errors.append({
                    "file": filename, "stage": "classify_candidate",
                    "error": str(exc),
                })
        classified = [
            proposal for proposal in proposals
            if proposal.get("predicted_class") != BACKGROUND_ID
        ]
        for proposal in sorted(classified, key=lambda item: item.get("decision_score", -float("inf")), reverse=True):
            choices = [
                (iou_xywh(proposal, box), idx) for idx, box in enumerate(gt_boxes)
                if idx not in class_matched and int(box["class_id"]) == int(proposal["predicted_class"])
            ]
            overlap, gt_index = max(choices, default=(0.0, -1))
            if overlap >= 0.5:
                class_true_positive += 1
                class_matched.add(gt_index)
        elapsed = time.perf_counter() - started
        small_gt = [box for box in gt_boxes if min(box["w"], box["h"]) < 32]
        small_matched = sum(
            1 for idx in class_matched if min(gt_boxes[idx]["w"], gt_boxes[idx]["h"]) < 32
        )
        result_rows.append({
            "filename": filename,
            "n_ground_truth": len(gt_boxes),
            "n_proposals": len(proposals),
            "candidate_recall_iou50": candidate_recall,
            "candidate_precision_iou50": candidate_precision,
            "candidate_true_positive_iou50": true_positive,
            "classified_detection_recall_iou50": class_true_positive / len(gt_boxes) if gt_boxes else float("nan"),
            "classified_detection_precision_iou50": class_true_positive / len(classified) if classified else 0.0,
            "n_small_ground_truth": len(small_gt),
            "small_sign_recall_iou50": small_matched / len(small_gt) if small_gt else float("nan"),
            "processing_seconds": elapsed,
        })
    result = pd.DataFrame(result_rows)
    if not result.empty:
        summary = {
            key: float(result[key].mean(skipna=True))
            for key in (
                "n_proposals", "candidate_recall_iou50", "candidate_precision_iou50",
                "classified_detection_recall_iou50", "classified_detection_precision_iou50",
                "small_sign_recall_iou50", "processing_seconds",
            )
        }
        result = pd.concat([result, pd.DataFrame([{"filename": "__MEAN__", **summary}])], ignore_index=True)
    return result, candidate_records, review_rows


def plot_candidate_results(results: pd.DataFrame, output: Path) -> None:
    if results.empty:
        return
    values = results[results["filename"] != "__MEAN__"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(values["n_proposals"], bins=12, color="#e39a37")
    axes[0].set_title("Số proposal trên mỗi ảnh")
    axes[0].set_xlabel("Proposal")
    axes[0].set_ylabel("Số ảnh")
    axes[1].bar(
        ["Candidate recall", "Candidate precision", "Phân loại + vị trí"],
        [
            values["candidate_recall_iou50"].mean(),
            values["candidate_precision_iou50"].mean(),
            values["classified_detection_recall_iou50"].mean(),
        ],
        color=["#377eb8", "#4daf4a", "#984ea3"],
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Tỷ lệ IoU ≥ 0,5")
    axes[1].set_title("Validation: không phải kết quả test")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def write_summary_report(
    summary: dict[str, Any],
    comparison: pd.DataFrame,
    candidate_results: pd.DataFrame,
    paths: dict[str, Path],
) -> None:
    best = comparison.iloc[0]
    candidate_means = candidate_results[candidate_results["filename"] == "__MEAN__"]
    candidate_text = "Chưa có kết quả candidate validation."
    if not candidate_means.empty:
        row = candidate_means.iloc[0]
        candidate_text = (
            f"- Candidate recall@IoU 0,5: {row.get('candidate_recall_iou50', float('nan')):.3f}\n"
            f"- Candidate precision@IoU 0,5: {row.get('candidate_precision_iou50', float('nan')):.3f}\n"
            f"- Proposal trung bình/ảnh: {row.get('n_proposals', float('nan')):.1f}\n"
            f"- Thời gian trung bình/ảnh: {row.get('processing_seconds', float('nan')):.3f} giây\n"
            f"- Detection recall sau phân loại: {row.get('classified_detection_recall_iou50', float('nan')):.3f}\n"
        )
    text = f"""# Báo cáo Flatten + SVM ({summary['mode']})

- Ảnh train / validation đã xử lý: {summary['images_processed']['train']} / {summary['images_processed']['val']}.
- Crop train / validation đã xử lý: {summary['classification_crops_processed']['train']} / {summary['classification_crops_processed']['val']}.
- Thời gian chạy: {summary['duration_seconds']:.1f} giây.
- Lỗi đọc/xử lý: {summary['errors']}.
- Cảnh báo chưa hội tụ của các cấu hình LinearSVC: {summary.get('convergence_warnings', 0)}; cấu hình lưu là cấu hình tốt nhất đã hội tụ trên validation.
- Test đã truy cập: không.
- Cấu hình tốt nhất trên validation: `{best['variant']}`, kernel `{best['kernel']}`, PCA `{best['pca']}`.
- Macro-F1 / accuracy validation: {best['macro_f1']:.3f} / {best['accuracy']:.3f}.

## Nhận xét

- Cấu hình tốt nhất trong thí nghiệm này là `{best['variant']}`; kết quả chỉ áp dụng cho validation của profile hiện tại.
- Grayscale giảm chiều và chi phí; RGB giữ thêm thông tin màu nhưng có nhiều đặc trưng hơn.
- PCA được so sánh riêng và chỉ fit trên train. PCA giảm chiều, không phát hiện biển báo.
- Flatten + SVM nhạy với lệch vị trí, biển nhỏ, ảnh mờ và nền phức tạp; cần đánh giá thêm trước khi chốt.
- Candidate dựa trên màu có thể bỏ sót biển bạc màu/che khuất và tạo nhiều false positive; kết quả dưới đây là baseline.

## Candidate detection trên validation

{candidate_text}
Candidate recall đo khả năng tạo vùng chứa biển; không đồng nghĩa detection hoàn chỉnh.
Điểm `decision_function` của SVM là decision score, không phải xác suất.

## Kết quả tái lập

- Bắt đầu: {summary['started_at']}
- Kết thúc: {summary['finished_at']}
- Seed: {SEED}
"""
    report_path = ROOT / "reports" / "classical_cv" / "flatten_v2" / summary["mode"] / "report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

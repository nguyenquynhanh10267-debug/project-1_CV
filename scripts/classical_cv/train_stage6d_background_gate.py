"""Train and evaluate a binary background gate on clean_v1 candidates."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import yaml
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.linear_model import SGDClassifier
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Initialize package before image_processing; detector/image_processing has an existing import cycle.
import traditional_ml  # noqa: F401
from image_processing import find_candidates
from traditional_ml.preprocessing import preprocess_for_svm


DATASET = ROOT / "data" / "processed" / "clean_v1"
METADATA_DIR = DATASET / "metadata"
IMAGE_MANIFEST = METADATA_DIR / "image_manifest.csv"
ANNOTATION_MANIFEST = METADATA_DIR / "detection_manifest.csv"
DATASET_METADATA = METADATA_DIR / "dataset_metadata.json"
HSV_DIR = ROOT / "reports" / "stage6b" / "clean_v1" / "candidate_generator"
HSV_THRESHOLDS_FILE = HSV_DIR / "hsv_thresholds.yaml"
HSV_CONFIG_FILE = HSV_DIR / "candidate_generator_config.json"
GENERATOR_SOURCE = ROOT / "src" / "image_processing.py"
BALANCED_MODEL_DIR = ROOT / "models" / "svm" / "clean_v1" / "classifier_balanced"
BALANCED_MODEL_FILE = BALANCED_MODEL_DIR / "svm_model.joblib"
BALANCED_METADATA_FILE = BALANCED_MODEL_DIR / "metadata.json"
BALANCED_PREPROCESSING_FILE = BALANCED_MODEL_DIR / "preprocessing_config.json"

MODEL_DIR = ROOT / "models" / "svm" / "clean_v1" / "background_gate"
REPORT_DIR = ROOT / "reports" / "stage6d"
EXPECTED_COUNTS = {
    "train": {"images": 1839, "gt": 4848},
    "val": {"images": 355, "gt": 805},
}
CLASS_IDS = set(range(52))
IOU_POSITIVE = 0.5
IOU_NEGATIVE = 0.3
PREDICTION_THRESHOLD = 0.0
FEATURE_SIZE = 32
FEATURE_COUNT = FEATURE_SIZE * FEATURE_SIZE * 3
LABEL_NAMES = {0: "Background", 1: "Sign"}
MODEL_PARAMS = {
    "type": "linear_svm",
    "implementation": "SGDClassifier",
    "loss": "hinge",
    "penalty": "l2",
    "alpha": 0.0001,
    "class_weight": "balanced",
    "max_iter": 1000,
    "tol": 0.001,
    "random_state": 42,
    "decision_threshold": PREDICTION_THRESHOLD,
}
GENERATOR_OPTIONS = {
    "min_side": 12,
    "nms_iou_threshold": 0.45,
    "morphology_mode": "open_close",
    "kernel_size": 3,
    "morphology_iterations": 1,
    "min_contour_area": 18.0,
    "aspect_ratio_min": 0.5,
    "aspect_ratio_max": 2.0,
    "max_side_fraction": None,
}
EXPECTED_GEOMETRY = {
    "gaussian_blur_kernel": [3, 3],
    "morphology_mode": "open_close",
    "morphology_kernel_shape": "ellipse",
    "morphology_kernel_size": [3, 3],
    "morphology_iterations": 1,
    "min_side": 12,
    "min_contour_area": 18.0,
    "aspect_ratio_min": 0.5,
    "aspect_ratio_max": 2.0,
    "max_side_fraction": None,
    "nms_iou_threshold": 0.45,
    "nms_suppresses_when_iou_greater_than_threshold": True,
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


def validate_inputs() -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[int, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    required = (
        IMAGE_MANIFEST,
        ANNOTATION_MANIFEST,
        DATASET_METADATA,
        HSV_THRESHOLDS_FILE,
        HSV_CONFIG_FILE,
        GENERATOR_SOURCE,
        BALANCED_MODEL_FILE,
        BALANCED_METADATA_FILE,
        BALANCED_PREPROCESSING_FILE,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Stage 6D inputs:\n" + "\n".join(missing))

    dataset_metadata = json.loads(DATASET_METADATA.read_text(encoding="utf-8"))
    if dataset_metadata.get("dataset_version") != "clean_v1":
        raise ValueError("Expected the clean_v1 dataset.")
    if dataset_metadata.get("test_accessed") is not False:
        raise ValueError("Dataset metadata does not attest test isolation.")
    if dataset_metadata.get("group_intersection_train_val") != 0:
        raise ValueError("Clean train/validation groups are not disjoint.")

    generator_config = json.loads(HSV_CONFIG_FILE.read_text(encoding="utf-8"))
    if generator_config.get("dataset_version") != "clean_v1":
        raise ValueError("HSV config is not versioned for clean_v1.")
    if generator_config.get("test_accessed") is not False:
        raise ValueError("HSV config does not attest no test access.")
    if generator_config.get("geometry") != EXPECTED_GEOMETRY:
        raise ValueError("Candidate Generator geometry differs from the frozen baseline.")
    hsv_hash = sha256_file(HSV_THRESHOLDS_FILE)
    if generator_config.get("thresholds_sha256") != hsv_hash:
        raise ValueError("HSV threshold SHA-256 does not match frozen config.")
    raw_thresholds = yaml.safe_load(
        HSV_THRESHOLDS_FILE.read_text(encoding="utf-8")
    )
    thresholds = {
        key: raw_thresholds[key] for key in ("red", "yellow", "blue")
    }

    balanced_metadata = json.loads(BALANCED_METADATA_FILE.read_text(encoding="utf-8"))
    if (
        balanced_metadata.get("stage") != "stage6c1"
        or balanced_metadata.get("dataset_version") != "clean_v1"
        or balanced_metadata.get("model_version") != "clean_v1_balanced"
    ):
        raise ValueError("Balanced SVM is not the approved clean_v1 Stage 6C.1 model.")
    if balanced_metadata.get("model_sha256") != sha256_file(BALANCED_MODEL_FILE):
        raise ValueError("Balanced SVM model hash mismatch.")
    if balanced_metadata.get("training_scope", {}).get("test_accessed") is not False:
        raise ValueError("Balanced SVM metadata does not attest no test access.")
    if balanced_metadata.get("training_scope", {}).get("validation_used_for_fit") is not False:
        raise ValueError("Balanced SVM metadata does not attest train-only fitting.")
    if balanced_metadata.get("model_parameters", {}).get("class_weight") != "balanced":
        raise ValueError("Expected the Stage 6C.1 balanced SVM.")
    preprocessing = json.loads(
        BALANCED_PREPROCESSING_FILE.read_text(encoding="utf-8")
    )
    if preprocessing != EXPECTED_PREPROCESSING:
        raise ValueError("Balanced SVM preprocessing differs from RGB32 baseline.")
    if balanced_metadata.get("preprocessing") != EXPECTED_PREPROCESSING:
        raise ValueError("Balanced SVM metadata preprocessing mismatch.")

    images: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for row in read_csv(IMAGE_MANIFEST):
        split = row["split"]
        if split not in images:
            raise ValueError(f"Disallowed split in clean image manifest: {split}")
        if row["split_original"] != "train":
            raise ValueError(f"Non-train provenance in clean split: {row['filename']}")
        image_path = (DATASET / row["image_path"]).resolve()
        expected_root = (DATASET / "detection" / "images" / split).resolve()
        if not image_path.is_relative_to(expected_root):
            raise ValueError(f"Image path escapes clean {split}: {image_path}")
        images[split].append({
            **row,
            "path": image_path,
            "width_int": int(row["width"]),
            "height_int": int(row["height"]),
        })
    for split, expected in EXPECTED_COUNTS.items():
        if len(images[split]) != expected["images"]:
            raise ValueError(
                f"{split} image count={len(images[split])}, expected {expected['images']}."
            )
        if len({row["filename"] for row in images[split]}) != len(images[split]):
            raise ValueError(f"Duplicate filenames in clean {split} manifest.")
        if any(not row["path"].is_file() for row in images[split]):
            raise FileNotFoundError(f"Missing image from clean {split} manifest.")

    annotations: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    annotation_counts: Counter[str] = Counter()
    for row in read_csv(ANNOTATION_MANIFEST):
        split = row["split"]
        if split not in images:
            raise ValueError(f"Disallowed annotation split: {split}")
        class_id = int(row["class_id"])
        if class_id not in CLASS_IDS:
            raise ValueError(f"Annotation class ID outside 0..51: {class_id}")
        key = (split, row["filename"])
        if not any(item["filename"] == row["filename"] for item in images[split]):
            raise ValueError(f"Annotation has no corresponding clean image: {key}")
        box = {
            "xmin": float(row["xmin"]),
            "ymin": float(row["ymin"]),
            "xmax": float(row["xmax"]),
            "ymax": float(row["ymax"]),
            "class_id": class_id,
        }
        if box["xmax"] <= box["xmin"] or box["ymax"] <= box["ymin"]:
            raise ValueError(f"Invalid GT box in clean manifest: {key}")
        annotations[key].append(box)
        annotation_counts[split] += 1
    for split, expected in EXPECTED_COUNTS.items():
        if annotation_counts[split] != expected["gt"]:
            raise ValueError(
                f"{split} GT count={annotation_counts[split]}, expected {expected['gt']}."
            )
        for image in images[split]:
            if len(annotations[(split, image["filename"])]) != int(image["n_bbox"]):
                raise ValueError(f"GT count differs from image manifest: {image['filename']}")
    return images, annotations, thresholds, generator_config, balanced_metadata


def iou_candidate_gt(
    candidate: dict[str, Any],
    gt: dict[str, Any],
) -> float:
    x1 = float(candidate["x"])
    y1 = float(candidate["y"])
    x2 = x1 + float(candidate["w"])
    y2 = y1 + float(candidate["h"])
    intersection_w = max(0.0, min(x2, gt["xmax"]) - max(x1, gt["xmin"]))
    intersection_h = max(0.0, min(y2, gt["ymax"]) - max(y1, gt["ymin"]))
    intersection = intersection_w * intersection_h
    area_candidate = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_gt = (gt["xmax"] - gt["xmin"]) * (gt["ymax"] - gt["ymin"])
    union = area_candidate + area_gt - intersection
    return intersection / union if union > 0 else 0.0


def label_candidates(
    candidates: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
) -> tuple[list[int], list[float], set[int]]:
    labels: list[int] = []
    max_ious: list[float] = []
    covered_gt: set[int] = set()
    for candidate in candidates:
        overlaps = [iou_candidate_gt(candidate, gt) for gt in gt_boxes]
        best_iou = max(overlaps, default=0.0)
        max_ious.append(best_iou)
        if best_iou >= IOU_POSITIVE:
            labels.append(1)
            for gt_index, overlap in enumerate(overlaps):
                if overlap >= IOU_POSITIVE:
                    covered_gt.add(gt_index)
        elif best_iou < IOU_NEGATIVE:
            labels.append(0)
        else:
            labels.append(-1)
    return labels, max_ious, covered_gt


def generate_for_image(
    image_row: dict[str, Any],
    thresholds: dict[str, Any],
    gt_boxes: list[dict[str, Any]],
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    list[int],
    list[float],
    set[int],
]:
    image = cv2.imread(str(image_row["path"]), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise OSError(f"Could not decode clean image: {image_row['path']}")
    if image.shape[:2] != (image_row["height_int"], image_row["width_int"]):
        raise ValueError(f"Image size differs from manifest: {image_row['filename']}")
    candidates = find_candidates(image, thresholds, **GENERATOR_OPTIONS)
    labels, max_ious, covered_gt = label_candidates(candidates, gt_boxes)
    for candidate in candidates:
        x, y, width, height = (
            int(candidate["x"]), int(candidate["y"]),
            int(candidate["w"]), int(candidate["h"]),
        )
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError(f"Invalid candidate geometry: {candidate}")
        if x + width > image.shape[1] or y + height > image.shape[0]:
            raise ValueError(f"Candidate outside image bounds: {candidate}")
    return image, candidates, labels, max_ious, covered_gt


def scan_train_candidates(
    images: list[dict[str, Any]],
    annotations: dict[tuple[str, str], list[dict[str, Any]]],
    thresholds: dict[str, Any],
) -> tuple[list[dict[str, Any]], Counter[str], int, float]:
    scan_started = time.perf_counter()
    image_stats: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    total_gt_uncovered = 0
    for image_row in tqdm(images, desc="Generate clean train candidates"):
        gt_boxes = annotations[("train", image_row["filename"])]
        image, candidates, labels, _, covered_gt = generate_for_image(
            image_row, thresholds, gt_boxes
        )
        del image
        count_by_label = Counter(labels)
        uncovered = len(gt_boxes) - len(covered_gt)
        total_gt_uncovered += uncovered
        totals["images"] += 1
        totals["candidates"] += len(candidates)
        totals["positive"] += count_by_label[1]
        totals["negative"] += count_by_label[0]
        totals["ignore"] += count_by_label[-1]
        totals["ground_truth"] += len(gt_boxes)
        totals["gt_without_positive_candidate"] += uncovered
        image_stats.append({
            "split": "train",
            "filename": image_row["filename"],
            "group_id": image_row["group_id"],
            "ground_truth": len(gt_boxes),
            "candidates": len(candidates),
            "positive": count_by_label[1],
            "negative": count_by_label[0],
            "ignore": count_by_label[-1],
            "gt_with_positive_candidate": len(covered_gt),
            "gt_without_positive_candidate": uncovered,
            "gate_kept": "",
        })
    return image_stats, totals, total_gt_uncovered, time.perf_counter() - scan_started


def build_training_features(
    images: list[dict[str, Any]],
    annotations: dict[tuple[str, str], list[dict[str, Any]]],
    thresholds: dict[str, Any],
    feature_memmap_path: Path,
    candidate_count: int,
) -> tuple[np.memmap, np.ndarray, float]:
    features = np.memmap(
        feature_memmap_path,
        dtype=np.float32,
        mode="w+",
        shape=(candidate_count, FEATURE_COUNT),
    )
    labels_out = np.empty(candidate_count, dtype=np.int8)
    cursor = 0
    started = time.perf_counter()
    for image_row in tqdm(images, desc="Extract labeled train candidate features"):
        gt_boxes = annotations[("train", image_row["filename"])]
        image, candidates, labels, _, _ = generate_for_image(
            image_row, thresholds, gt_boxes
        )
        selected = [
            (candidate, label)
            for candidate, label in zip(candidates, labels, strict=True)
            if label in (0, 1)
        ]
        batch_features = []
        batch_labels = []
        for candidate, label in selected:
            x, y, width, height = (
                int(candidate["x"]), int(candidate["y"]),
                int(candidate["w"]), int(candidate["h"]),
            )
            crop = image[y:y + height, x:x + width]
            if crop.size == 0:
                raise ValueError(f"Empty train candidate crop: {image_row['filename']}")
            feature = preprocess_for_svm(
                crop, size=FEATURE_SIZE, mode="rgb", blur=False, clahe=False
            )
            if feature.shape != (FEATURE_COUNT,) or feature.dtype != np.float32:
                raise ValueError(f"Unexpected candidate feature: {feature.shape}/{feature.dtype}")
            batch_features.append(feature)
            batch_labels.append(label)
        end = cursor + len(batch_labels)
        if end > candidate_count:
            raise RuntimeError("Training candidate count changed between passes.")
        if batch_features:
            features[cursor:end] = np.stack(batch_features)
            labels_out[cursor:end] = batch_labels
        cursor = end
        del image, candidates, labels, selected, batch_features
    features.flush()
    if cursor != candidate_count:
        raise RuntimeError(
            f"Training candidate count changed between passes: {cursor} != {candidate_count}"
        )
    if set(np.unique(labels_out)) != {0, 1}:
        raise ValueError("Training set must contain positive and negative candidates.")
    return features, labels_out, time.perf_counter() - started


def evaluate_validation(
    images: list[dict[str, Any]],
    annotations: dict[tuple[str, str], list[dict[str, Any]]],
    thresholds: dict[str, Any],
    model: SGDClassifier,
) -> tuple[
    list[dict[str, Any]],
    Counter[str],
    list[dict[str, Any]],
    np.ndarray,
    dict[str, Any],
    float,
    float,
    float,
]:
    image_stats: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    gt_rows: list[dict[str, Any]] = []
    all_true: list[int] = []
    all_predicted: list[int] = []
    all_scores: list[float] = []
    feature_preprocess_seconds = 0.0
    inference_seconds = 0.0
    candidate_generation_seconds = 0.0
    for image_row in tqdm(images, desc="Evaluate gate on clean validation"):
        gt_boxes = annotations[("val", image_row["filename"])]
        candidate_start = time.perf_counter()
        image, candidates, labels, max_ious, covered_gt = generate_for_image(
            image_row, thresholds, gt_boxes
        )
        candidate_generation_seconds += time.perf_counter() - candidate_start
        candidate_features = []
        candidate_indices = []
        feature_start = time.perf_counter()
        for candidate_index, (candidate, label) in enumerate(
            zip(candidates, labels, strict=True)
        ):
            x, y, width, height = (
                int(candidate["x"]), int(candidate["y"]),
                int(candidate["w"]), int(candidate["h"]),
            )
            crop = image[y:y + height, x:x + width]
            if crop.size == 0:
                raise ValueError(f"Empty validation candidate crop: {image_row['filename']}")
            feature = preprocess_for_svm(
                crop, size=FEATURE_SIZE, mode="rgb", blur=False, clahe=False
            )
            candidate_features.append(feature)
            candidate_indices.append(candidate_index)
        feature_preprocess_seconds += time.perf_counter() - feature_start

        predicted = np.zeros(len(candidates), dtype=np.int8)
        decision_scores = np.full(len(candidates), -np.inf, dtype=np.float64)
        if candidate_features:
            feature_matrix = np.stack(candidate_features).astype(np.float32, copy=False)
            inference_start = time.perf_counter()
            scores = np.asarray(model.decision_function(feature_matrix)).reshape(-1)
            inference_seconds += time.perf_counter() - inference_start
            decision_scores[np.asarray(candidate_indices, dtype=np.int64)] = scores
            predicted[np.asarray(candidate_indices, dtype=np.int64)] = (
                scores >= PREDICTION_THRESHOLD
            ).astype(np.int8)

        counts = Counter(labels)
        gt_covered_after: set[int] = set()
        for gt_index, gt_box in enumerate(gt_boxes):
            eligible = [
                candidate_index
                for candidate_index, label in enumerate(labels)
                if label == 1 and iou_candidate_gt(candidates[candidate_index], gt_box) >= IOU_POSITIVE
            ]
            kept = [
                candidate_index for candidate_index in eligible
                if predicted[candidate_index] == 1
            ]
            if eligible:
                if kept:
                    gt_covered_after.add(gt_index)
            best_iou = max(
                (
                    iou_candidate_gt(candidate, gt_box)
                    for candidate in candidates
                ),
                default=0.0,
            )
            gt_rows.append({
                "split": "val",
                "filename": image_row["filename"],
                "gt_index": gt_index,
                "class_id": gt_box["class_id"],
                "max_candidate_iou": best_iou,
                "covered_before_gate": bool(eligible),
                "covered_after_gate": bool(kept),
                "lost_after_gate": bool(eligible) and not bool(kept),
                "positive_candidates_before_gate": len(eligible),
                "positive_candidates_kept": len(kept),
            })

        labeled_count = 0
        labeled_correct = 0
        for candidate_index, label in enumerate(labels):
            if label not in (0, 1):
                continue
            all_true.append(label)
            all_predicted.append(int(predicted[candidate_index]))
            all_scores.append(float(decision_scores[candidate_index]))
            labeled_count += 1
            labeled_correct += int(predicted[candidate_index] == label)

        kept_count = int(np.sum(predicted == 1))
        totals["images"] += 1
        totals["candidates"] += len(candidates)
        totals["positive"] += counts[1]
        totals["negative"] += counts[0]
        totals["ignore"] += counts[-1]
        totals["ground_truth"] += len(gt_boxes)
        totals["gt_covered_before_gate"] += len(covered_gt)
        totals["gt_covered_after_gate"] += len(gt_covered_after)
        totals["gt_without_candidate"] += len(gt_boxes) - len(covered_gt)
        totals["gt_lost_after_gate"] += len(covered_gt) - len(gt_covered_after)
        totals["candidates_kept"] += kept_count
        totals["candidates_removed"] += len(candidates) - kept_count

        image_stats.append({
            "split": "val",
            "filename": image_row["filename"],
            "group_id": image_row["group_id"],
            "ground_truth": len(gt_boxes),
            "candidates": len(candidates),
            "positive": counts[1],
            "negative": counts[0],
            "ignore": counts[-1],
            "gt_with_positive_candidate": len(covered_gt),
            "gt_without_positive_candidate": len(gt_boxes) - len(covered_gt),
            "gate_kept": kept_count,
            "gate_removed": len(candidates) - kept_count,
            "labeled_candidates": labeled_count,
            "labeled_candidate_accuracy": (
                labeled_correct / labeled_count if labeled_count else "N/A"
            ),
        })
        del image, candidates, candidate_features

    y_true = np.asarray(all_true, dtype=np.int8)
    y_pred = np.asarray(all_predicted, dtype=np.int8)
    y_score = np.asarray(all_scores, dtype=np.float64)
    if not len(y_true) or set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Validation labeled candidates must include both classes.")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Background", "Sign"],
        output_dict=True,
        zero_division=0,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    metrics = {
        "labeled_candidates": int(len(y_true)),
        "positive_candidates": int(np.sum(y_true == 1)),
        "negative_candidates": int(np.sum(y_true == 0)),
        "classification_accuracy": float(np.mean(y_true == y_pred)),
        "sign_precision": float(precision[1]),
        "sign_recall": float(recall[1]),
        "sign_f1": float(f1[1]),
        "background_precision": float(precision[0]),
        "background_recall": float(recall[0]),
        "background_f1": float(f1[0]),
        "sign_pr_auc_average_precision": float(average_precision_score(y_true, y_score)),
        "prediction_threshold": PREDICTION_THRESHOLD,
        "positive_support": int(support[1]),
        "negative_support": int(support[0]),
        "classification_report": report,
    }
    return (
        image_stats, totals, gt_rows, matrix, metrics,
        feature_preprocess_seconds, inference_seconds,
        candidate_generation_seconds,
    )


def save_and_report(
    model: SGDClassifier,
    images: dict[str, list[dict[str, Any]]],
    train_image_stats: list[dict[str, Any]],
    train_totals: Counter[str],
    val_image_stats: list[dict[str, Any]],
    val_totals: Counter[str],
    gt_rows: list[dict[str, Any]],
    val_matrix: np.ndarray,
    val_metrics: dict[str, Any],
    train_extract_seconds: float,
    train_generation_seconds: float,
    val_preprocess_seconds: float,
    val_generation_seconds: float,
    val_inference_seconds: float,
    fit_seconds: float,
    hsv_hash: str,
    hsv_config: dict[str, Any],
    balanced_metadata: dict[str, Any],
    source_hashes: dict[str, str],
    fit_warnings: list[str],
    reloaded_prediction_ok: bool,
    reloaded_sample_class: int,
) -> None:
    model_path = MODEL_DIR / "background_gate.joblib"
    if not MODEL_DIR.is_dir() or not REPORT_DIR.is_dir() or not model_path.is_file():
        raise FileNotFoundError("Saved Stage 6D model/output directories are incomplete.")
    model_hash = sha256_file(model_path)

    aggregate_rows = []
    for split, totals in (("train", train_totals), ("val", val_totals)):
        aggregate_rows.append({
            "record_type": "aggregate",
            "split": split,
            "filename": "",
            "images": totals["images"],
            "ground_truth": totals["ground_truth"],
            "candidates": totals["candidates"],
            "positive": totals["positive"],
            "negative": totals["negative"],
            "ignore": totals["ignore"],
            "gt_with_positive_candidate": (
                totals["ground_truth"] - totals.get("gt_without_positive_candidate", 0)
                if split == "train" else totals["gt_covered_before_gate"]
            ),
            "gt_without_positive_candidate": totals.get(
                "gt_without_positive_candidate", 0
            ) if split == "train" else totals["gt_without_candidate"],
            "gate_kept": totals.get("candidates_kept", ""),
            "gate_removed": totals.get("candidates_removed", ""),
        })
    per_image_rows = [
        {"record_type": "per_image", "images": 1, **row}
        for row in train_image_stats + val_image_stats
    ]
    candidate_fields = [
        "record_type", "split", "filename", "group_id", "images",
        "ground_truth", "candidates", "positive", "negative", "ignore",
        "gt_with_positive_candidate", "gt_without_positive_candidate",
        "gate_kept", "gate_removed", "labeled_candidates",
        "labeled_candidate_accuracy",
    ]
    write_csv(
        REPORT_DIR / "candidate_statistics.csv",
        aggregate_rows + per_image_rows,
        candidate_fields,
    )

    labels = [0, 1]
    report_rows = []
    for label in labels:
        row = val_metrics["classification_report"][LABEL_NAMES[label]]
        report_rows.append({
            "class_id": label,
            "class_name": LABEL_NAMES[label],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1-score"],
            "support": int(row["support"]),
        })
    report_rows.append({
        "class_id": "",
        "class_name": "macro avg",
        **{
            "precision": val_metrics["classification_report"]["macro avg"]["precision"],
            "recall": val_metrics["classification_report"]["macro avg"]["recall"],
            "f1": val_metrics["classification_report"]["macro avg"]["f1-score"],
            "support": val_metrics["labeled_candidates"],
        },
    })
    report_rows.append({
        "class_id": "",
        "class_name": "weighted avg",
        **{
            "precision": val_metrics["classification_report"]["weighted avg"]["precision"],
            "recall": val_metrics["classification_report"]["weighted avg"]["recall"],
            "f1": val_metrics["classification_report"]["weighted avg"]["f1-score"],
            "support": val_metrics["labeled_candidates"],
        },
    })
    write_csv(
        REPORT_DIR / "classification_report.csv",
        report_rows,
        ["class_id", "class_name", "precision", "recall", "f1", "support"],
    )
    write_csv(
        REPORT_DIR / "confusion_matrix.csv",
        [
            {
                "true_class_id": labels[index],
                "true_class_name": LABEL_NAMES[labels[index]],
                "predicted_0_background": int(val_matrix[index, 0]),
                "predicted_1_sign": int(val_matrix[index, 1]),
            }
            for index in range(2)
        ],
        [
            "true_class_id", "true_class_name",
            "predicted_0_background", "predicted_1_sign",
        ],
    )

    val_gt = val_totals["ground_truth"]
    before = val_totals["gt_covered_before_gate"]
    after = val_totals["gt_covered_after_gate"]
    detection_retention = [
        {
            "split": "val",
            "ground_truth_boxes": val_gt,
            "gt_with_candidate_iou_ge_0_5_before_gate": before,
            "gt_with_candidate_iou_ge_0_5_after_gate": after,
            "gt_without_candidate_before_gate": val_gt - before,
            "gt_lost_by_gate": before - after,
            "gt_coverage_before_gate": before / val_gt if val_gt else 0.0,
            "gt_coverage_after_gate": after / val_gt if val_gt else 0.0,
            "gate_retention_of_precovered_gt": after / before if before else 0.0,
            "candidates_before_gate": val_totals["candidates"],
            "candidates_kept_after_gate": val_totals["candidates_kept"],
            "candidates_removed_by_gate": val_totals["candidates_removed"],
            "mean_candidates_before_per_image": val_totals["candidates"] / val_totals["images"],
            "mean_candidates_after_per_image": val_totals["candidates_kept"] / val_totals["images"],
            "labeled_negative_candidates": val_metrics["negative_candidates"],
            "negative_candidates_rejected": int(val_matrix[0, 0]),
            "negative_candidate_removal_rate": (
                int(val_matrix[0, 0]) / val_metrics["negative_candidates"]
                if val_metrics["negative_candidates"] else 0.0
            ),
        }
    ]
    write_csv(
        REPORT_DIR / "detection_retention.csv",
        detection_retention,
        list(detection_retention[0]),
    )
    write_csv(
        REPORT_DIR / "ground_truth_retention_details.csv",
        gt_rows,
        [
            "split", "filename", "gt_index", "class_id", "max_candidate_iou",
            "covered_before_gate", "covered_after_gate", "lost_after_gate",
            "positive_candidates_before_gate", "positive_candidates_kept",
        ],
    )
    write_csv(
        REPORT_DIR / "validation_metrics.csv",
        [{
            **{
                key: value for key, value in val_metrics.items()
                if key != "classification_report"
            },
            "train_candidates": train_totals["candidates"],
            "train_positives": train_totals["positive"],
            "train_negatives": train_totals["negative"],
            "train_ignored": train_totals["ignore"],
            "training_seconds": fit_seconds,
            "train_feature_extraction_seconds": train_extract_seconds,
            "train_candidate_generation_seconds": train_generation_seconds,
            "validation_feature_extraction_seconds": val_preprocess_seconds,
            "validation_candidate_generation_seconds": val_generation_seconds,
            "validation_decision_function_seconds": val_inference_seconds,
            "fit_warnings": " | ".join(fit_warnings),
        }],
        [
            "labeled_candidates", "positive_candidates", "negative_candidates",
            "classification_accuracy", "sign_precision", "sign_recall", "sign_f1",
            "background_precision", "background_recall", "background_f1",
            "sign_pr_auc_average_precision", "prediction_threshold",
            "positive_support", "negative_support", "train_candidates",
            "train_positives", "train_negatives", "train_ignored",
            "training_seconds", "train_feature_extraction_seconds",
            "train_candidate_generation_seconds",
            "validation_feature_extraction_seconds",
            "validation_candidate_generation_seconds",
            "validation_decision_function_seconds", "fit_warnings",
        ],
    )

    candidates_before = val_totals["candidates"]
    candidate_reduce = (
        val_totals["candidates_removed"] / candidates_before
        if candidates_before else 0.0
    )
    lines = [
        "# Stage 6D — Background Gate clean_v1",
        "",
        "- Phạm vi: huấn luyện binary gate trên candidates từ clean train; đánh giá candidates từ clean validation. Không chạy full detection hoặc tạo visualization.",
        "- Pipeline: Candidate Generator clean HSV đã freeze → Background Gate → (Balanced SVM chưa gọi trong phase này).",
        "- Candidate Generator giữ nguyên: HSV clean_v1, blur 3×3, morphology open/close ellipse 3×3 ×1, min side 12, contour area 18, aspect 0,5–2,0, NMS IoU 0,45.",
        "- Nhãn: positive nếu max IoU≥0,5; negative nếu max IoU<0,3; ignore nếu 0,3≤max IoU<0,5. Ignore bị loại khỏi fit và binary metrics.",
        "- Negative là weak labels: candidate không khớp annotation có thể vẫn chứa biển chưa được gán nhãn; vì vậy precision và negative-removal rate cần diễn giải thận trọng.",
        "- Classifier: linear SVM bằng `SGDClassifier(loss='hinge', penalty='l2')`, `class_weight='balanced'`. Chọn linear/SGD thay RBF vì train có nhiều chục nghìn proposal, 3.072 features và mất cân bằng mạnh; RBF kernel SVC sẽ có chi phí bộ nhớ/thời gian lớn.",
        "- Ngưỡng dự đoán đóng trước validation: decision score ≥0 → Sign, <0 → Background. Không tune threshold trên validation.",
        "- Validation candidate count đã được đọc một lần trước fit để ước lượng khối lượng tính toán; không dùng GT labels, classification metrics hay detection retention khi chọn classifier/threshold.",
        "",
        "## Candidate statistics",
        "",
        "| Split | Ảnh | GT | Candidates | Positive | Negative | Ignore | GT không có positive candidate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Train | {train_totals['images']} | {train_totals['ground_truth']} | {train_totals['candidates']} | {train_totals['positive']} | {train_totals['negative']} | {train_totals['ignore']} | {train_totals['gt_without_positive_candidate']} |",
        f"| Validation | {val_totals['images']} | {val_totals['ground_truth']} | {val_totals['candidates']} | {val_totals['positive']} | {val_totals['negative']} | {val_totals['ignore']} | {val_totals['gt_without_candidate']} |",
        "",
        f"- Tỷ lệ positive/negative train: {train_totals['positive']/train_totals['negative']:.4f} ({train_totals['positive']}:{train_totals['negative']}).",
        "- `candidate_statistics.csv` có tổng hợp split và một dòng cho từng ảnh để xem phân bố proposals.",
        "",
        "## Binary classification validation",
        "",
        f"- Đánh giá trên {val_metrics['labeled_candidates']} candidates có nhãn binary; ignore không tính. Prediction threshold: **{PREDICTION_THRESHOLD:.1f}** decision score.",
        "",
        "| Metric (Sign positive) | Giá trị |",
        "|---|---:|",
        f"| Precision | {val_metrics['sign_precision']:.4f} |",
        f"| Recall | {val_metrics['sign_recall']:.4f} |",
        f"| F1 | {val_metrics['sign_f1']:.4f} |",
        f"| PR-AUC (Average Precision) | {val_metrics['sign_pr_auc_average_precision']:.4f} |",
        f"| Candidate binary accuracy | {val_metrics['classification_accuracy']:.4f} |",
        "",
        "Confusion matrix lưu theo thứ tự true/predicted `[Background, Sign]` trong `confusion_matrix.csv`.",
        "",
        "## Retention ở mức GT",
        "",
        f"- Candidate Generator có candidate IoU≥0,5 cho **{before}/{val_gt} GT** trước gate ({before/val_gt:.1%}).",
        f"- Sau gate còn candidate IoU≥0,5 cho **{after}/{val_gt} GT** ({after/val_gt:.1%} toàn bộ GT; {after/before:.1%} trong các GT đã có candidate).",
        f"- Gate làm mất **{before-after} GT** vốn có candidate trước gate; thêm {val_gt-before} GT vốn không có candidate.",
        f"- Candidates: {candidates_before} trước → {val_totals['candidates_kept']} sau gate; trung bình {candidates_before/val_totals['images']:.2f} → {val_totals['candidates_kept']/val_totals['images']:.2f} mỗi ảnh.",
        f"- Candidate volume giảm {candidate_reduce:.1%}. Trong candidates negative có nhãn, gate loại {int(val_matrix[0,0])}/{val_metrics['negative_candidates']} ({int(val_matrix[0,0])/val_metrics['negative_candidates']:.1%}) theo weak labels.",
        "",
        "## Tính thời gian và tính toàn vẹn",
        "",
        f"- Fit: {fit_seconds:.2f}s; train candidate crop/preprocessing: {train_extract_seconds:.2f}s.",
        f"- Train candidate scan: {train_generation_seconds:.2f}s; validation candidate generation/labeling: {val_generation_seconds:.2f}s.",
        f"- Validation crop preprocessing: {val_preprocess_seconds:.2f}s; decision function: {val_inference_seconds:.2f}s.",
        f"- Balanced SVM không huấn luyện lại; SHA-256 được ghi trong metadata: `{balanced_metadata['model_sha256']}`.",
        "- Không truy cập original test/unknown; không sửa clean dataset/manifest; không dùng Candidate SVM Stage 4, model Stage 6B cũ, scaler/PCA cũ hay HSV cũ.",
        "- Không chạy Candidate Generator → Gate → Balanced SVM để xuất detection; không sinh ảnh visualization.",
        "",
        "## Hạn chế và sẵn sàng Stage 6E",
        "",
        "- Nhãn background suy ra từ IoU với annotation, không xác minh ngữ nghĩa toàn ảnh; biển chưa annotate có thể bị gán negative.",
        "- Ignore candidates bị bỏ khỏi classifier metrics, nhưng gate vẫn dự đoán mọi validation proposal để đo tổng số giữ/bỏ và GT retention.",
        "- Candidate Generator chỉ bao phủ một phần GT; gate không thể phục hồi GT không có proposal.",
        f"- **Chất lượng gate:** Sign recall {val_metrics['sign_recall']:.1%}; GT retention sau gate {after/val_gt:.1%}, mất {before-after} GT có proposal.",
        "- **Sẵn sàng:** model có thể load và chạy độc lập, nhưng chỉ nên tích hợp vào Stage 6E như một ứng viên cần đánh giá trên validation end-to-end; kết quả này chưa chứng minh toàn hệ thống detection hoàn thiện.",
        "",
        "## Artifacts",
        "",
        "- Model: `models/svm/clean_v1/background_gate/background_gate.joblib`.",
        "- Config/model metadata: `preprocessing_config.json`, `metadata.json`.",
        "- Reports: `candidate_statistics.csv`, `classification_report.csv`, `confusion_matrix.csv`, `validation_metrics.csv`, `detection_retention.csv`, `ground_truth_retention_details.csv`.",
    ]
    (REPORT_DIR / "stage6d_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    if MODEL_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite model directory: {MODEL_DIR}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report directory: {REPORT_DIR}")
    images, annotations, thresholds, frozen_config, balanced_metadata = validate_inputs()
    source_hashes = {
        "candidate_generator": sha256_file(GENERATOR_SOURCE),
        "candidate_generator_config": sha256_file(HSV_CONFIG_FILE),
        "image_manifest": sha256_file(IMAGE_MANIFEST),
        "detection_manifest": sha256_file(ANNOTATION_MANIFEST),
    }
    train_stats, train_totals, _, train_generation_seconds = scan_train_candidates(
        images["train"], annotations, thresholds
    )
    if train_totals["candidates"] != (
        train_totals["positive"] + train_totals["negative"] + train_totals["ignore"]
    ):
        raise RuntimeError("Training candidate label counts do not sum to candidate total.")
    if train_totals["positive"] == 0 or train_totals["negative"] == 0:
        raise ValueError("Training candidates must contain both labels.")

    with tempfile.TemporaryDirectory(prefix="stage6d_clean_v1_") as temporary_dir:
        feature_path = Path(temporary_dir) / "train_features.dat"
        x_train, y_train, train_extract_seconds = build_training_features(
            images["train"],
            annotations,
            thresholds,
            feature_path,
            train_totals["positive"] + train_totals["negative"],
        )
        if len(y_train) != train_totals["positive"] + train_totals["negative"]:
            raise RuntimeError("Unexpected count of labeled training features.")
        if not np.isfinite(x_train).all():
            raise ValueError("Training candidate features contain NaN/Inf.")

        model = SGDClassifier(
            loss=MODEL_PARAMS["loss"],
            penalty=MODEL_PARAMS["penalty"],
            alpha=MODEL_PARAMS["alpha"],
            class_weight=MODEL_PARAMS["class_weight"],
            max_iter=MODEL_PARAMS["max_iter"],
            tol=MODEL_PARAMS["tol"],
            random_state=MODEL_PARAMS["random_state"],
        )
        fit_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        fit_warnings = [str(item.message) for item in caught]
        x_train.flush()
        x_train._mmap.close()
        del x_train

    # Validation is processed only after gate parameters and the decision threshold are fixed.
    (
        val_stats,
        val_totals,
        gt_rows,
        val_matrix,
        val_metrics,
        val_preprocess_seconds,
        val_inference_seconds,
        val_generation_seconds,
    ) = evaluate_validation(
        images["val"], annotations, thresholds, model
    )
    if val_totals["candidates"] != 17667 or val_totals["gt_covered_before_gate"] != 319:
        raise ValueError(
            "Candidate Generator consistency check failed against frozen Stage 6B Phase 1B: "
            f"candidates={val_totals['candidates']}, covered_gt={val_totals['gt_covered_before_gate']}."
        )
    if val_totals["images"] != EXPECTED_COUNTS["val"]["images"]:
        raise ValueError("Validation image count mismatch.")

    train_positive_ratio = train_totals["positive"] / (
        train_totals["positive"] + train_totals["negative"]
    )
    if not 0 < train_positive_ratio < 1:
        raise ValueError("Invalid train class ratio.")

    # Make output locations before reload so the saved bundle is what is actually tested.
    if MODEL_DIR.exists() or REPORT_DIR.exists():
        raise FileExistsError("Stage 6D output path appeared during inference.")
    MODEL_DIR.mkdir(parents=True)
    REPORT_DIR.mkdir(parents=True)
    model_path = MODEL_DIR / "background_gate.joblib"
    joblib.dump(model, model_path, compress=3)
    model_hash = sha256_file(model_path)
    preprocessing = {
        **EXPECTED_PREPROCESSING,
        "gate_label_mapping": {"0": "Background", "1": "Sign"},
        "candidate_crop_coordinates": "xywh in original image pixels",
    }
    (MODEL_DIR / "preprocessing_config.json").write_text(
        json.dumps(preprocessing, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "artifact_type": "binary_candidate_background_gate",
        "stage": "stage6d",
        "dataset_version": "clean_v1",
        "model_version": "clean_v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_file": model_path.name,
        "model_sha256": model_hash,
        "model_parameters": MODEL_PARAMS,
        "preprocessing": preprocessing,
        "candidate_generator": {
            "source": "src/image_processing.py",
            "source_sha256": source_hashes["candidate_generator"],
            "thresholds_file": "reports/stage6b/clean_v1/candidate_generator/hsv_thresholds.yaml",
            "thresholds_sha256": sha256_file(HSV_THRESHOLDS_FILE),
            "frozen_config_sha256": source_hashes["candidate_generator_config"],
            "geometry": EXPECTED_GEOMETRY,
        },
        "labeling": {
            "positive_if_max_iou_gte": IOU_POSITIVE,
            "negative_if_max_iou_lt": IOU_NEGATIVE,
            "ignore_if_max_iou_inclusive_range": [IOU_NEGATIVE, IOU_POSITIVE],
            "max_iou_computed_against_all_image_gt": True,
            "unmatched_candidates_are_weak_negatives": True,
            "annotation_completeness_limit": "Unannotated true signs can become weak negative samples.",
        },
        "training_scope": {
            "train_images": train_totals["images"],
            "train_ground_truth_boxes": train_totals["ground_truth"],
            "train_candidates": train_totals["candidates"],
            "train_positive_candidates": train_totals["positive"],
            "train_negative_candidates": train_totals["negative"],
            "train_ignored_candidates": train_totals["ignore"],
            "train_gt_without_positive_candidate": train_totals["gt_without_positive_candidate"],
            "validation_used_for_fit": False,
            "test_accessed": False,
            "unknown_images_used": False,
            "train_image_manifest_sha256": source_hashes["image_manifest"],
            "train_detection_manifest_sha256": source_hashes["detection_manifest"],
        },
        "validation": {
            "images": val_totals["images"],
            "ground_truth_boxes": val_totals["ground_truth"],
            "candidates": val_totals["candidates"],
            "positive_candidates": val_totals["positive"],
            "negative_candidates": val_totals["negative"],
            "ignored_candidates": val_totals["ignore"],
            "metrics": {
                key: value for key, value in val_metrics.items()
                if key != "classification_report"
            },
            "validation_was_used_for_threshold_tuning": False,
            "validation_proposal_count_was_inspected_before_fit_for_resource_planning": True,
        },
        "balanced_svm": {
            "model_sha256": balanced_metadata["model_sha256"],
            "retrained": False,
        },
        "fit_seconds": fit_seconds,
        "train_feature_extraction_seconds": train_extract_seconds,
        "validation_feature_extraction_seconds": val_preprocess_seconds,
        "validation_decision_function_seconds": val_inference_seconds,
        "fit_warnings": fit_warnings,
    }
    metadata_path = MODEL_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    reloaded_model = joblib.load(model_path)
    sample_candidate = None
    sample_image = None
    sample_path = None
    for image_row in images["val"]:
        gt_boxes = annotations[("val", image_row["filename"])]
        image, candidates, labels, _, _ = generate_for_image(
            image_row, thresholds, gt_boxes
        )
        for candidate, label in zip(candidates, labels, strict=True):
            if label in (0, 1):
                sample_candidate = candidate
                sample_image = image
                sample_path = image_row["filename"]
                break
        if sample_candidate is not None:
            break
    if sample_candidate is None or sample_image is None or sample_path is None:
        raise RuntimeError("No validation candidate available for model reload check.")
    x, y, width, height = (
        sample_candidate["x"], sample_candidate["y"],
        sample_candidate["w"], sample_candidate["h"],
    )
    sample_crop = sample_image[y:y + height, x:x + width]
    sample_feature = preprocess_for_svm(
        sample_crop, size=FEATURE_SIZE, mode="rgb", blur=False, clahe=False
    ).reshape(1, -1)
    expected_prediction = int(model.predict(sample_feature)[0])
    reloaded_prediction = int(reloaded_model.predict(sample_feature)[0])
    if expected_prediction != reloaded_prediction:
        raise RuntimeError("Reloaded background gate prediction mismatch.")
    if sha256_file(model_path) != model_hash:
        raise RuntimeError("Background gate SHA-256 changed after reload.")
    metadata["reload_check"] = {
        "passed": True,
        "sample_filename": sample_path,
        "sample_prediction": reloaded_prediction,
        "prediction_matches_in_memory_model": True,
        "model_sha256_verified": True,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    source_hashes.update({
        "candidate_generator": sha256_file(GENERATOR_SOURCE),
        "candidate_generator_config": sha256_file(HSV_CONFIG_FILE),
        "image_manifest": sha256_file(IMAGE_MANIFEST),
        "detection_manifest": sha256_file(ANNOTATION_MANIFEST),
    })
    save_and_report(
        model=model,
        images=images,
        train_image_stats=train_stats,
        train_totals=train_totals,
        val_image_stats=val_stats,
        val_totals=val_totals,
        gt_rows=gt_rows,
        val_matrix=val_matrix,
        val_metrics=val_metrics,
        train_extract_seconds=train_extract_seconds,
        train_generation_seconds=train_generation_seconds,
        val_preprocess_seconds=val_preprocess_seconds,
        val_generation_seconds=val_generation_seconds,
        val_inference_seconds=val_inference_seconds,
        fit_seconds=fit_seconds,
        hsv_hash=sha256_file(HSV_THRESHOLDS_FILE),
        hsv_config=frozen_config,
        balanced_metadata=balanced_metadata,
        source_hashes=source_hashes,
        fit_warnings=fit_warnings,
        reloaded_prediction_ok=True,
        reloaded_sample_class=reloaded_prediction,
    )
    print(json.dumps({
        "train": {
            "candidates": train_totals["candidates"],
            "positive": train_totals["positive"],
            "negative": train_totals["negative"],
            "ignore": train_totals["ignore"],
            "gt_without_positive_candidate": train_totals["gt_without_positive_candidate"],
        },
        "validation": {
            "candidates": val_totals["candidates"],
            "positive": val_totals["positive"],
            "negative": val_totals["negative"],
            "ignore": val_totals["ignore"],
            "sign_precision": val_metrics["sign_precision"],
            "sign_recall": val_metrics["sign_recall"],
            "sign_f1": val_metrics["sign_f1"],
            "sign_pr_auc_average_precision": val_metrics["sign_pr_auc_average_precision"],
            "gt_covered_before_gate": val_totals["gt_covered_before_gate"],
            "gt_covered_after_gate": val_totals["gt_covered_after_gate"],
            "gt_lost_after_gate": val_totals["gt_lost_after_gate"],
            "candidates_kept": val_totals["candidates_kept"],
            "candidates_removed": val_totals["candidates_removed"],
        },
        "training_seconds": fit_seconds,
        "train_feature_extraction_seconds": train_extract_seconds,
        "train_candidate_generation_seconds": train_generation_seconds,
        "validation_feature_extraction_seconds": val_preprocess_seconds,
        "validation_candidate_generation_seconds": val_generation_seconds,
        "validation_decision_function_seconds": val_inference_seconds,
        "model_hash": model_hash,
        "reload_prediction_check": metadata["reload_check"],
        "report_dir": str(REPORT_DIR),
        "model_dir": str(MODEL_DIR),
        "test_accessed": False,
        "validation_labels_used_before_fit": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

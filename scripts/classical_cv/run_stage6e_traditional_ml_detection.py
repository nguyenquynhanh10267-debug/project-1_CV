"""Run the frozen clean_v1 Traditional ML detection pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import traditional_ml  # noqa: F401
from image_processing import find_candidates
from traditional_ml.preprocessing import preprocess_for_svm


DATASET_DIR = ROOT / "data" / "processed" / "clean_v1"
METADATA_DIR = DATASET_DIR / "metadata"
IMAGE_MANIFEST = METADATA_DIR / "image_manifest.csv"
ANNOTATION_MANIFEST = METADATA_DIR / "detection_manifest.csv"
DATASET_METADATA = METADATA_DIR / "dataset_metadata.json"
HSV_DIR = ROOT / "reports" / "stage6b" / "clean_v1" / "candidate_generator"
HSV_FILE = HSV_DIR / "hsv_thresholds.yaml"
GENERATOR_CONFIG_FILE = HSV_DIR / "candidate_generator_config.json"
GENERATOR_SOURCE = ROOT / "src" / "image_processing.py"
GATE_DIR = ROOT / "models" / "svm" / "clean_v1" / "background_gate"
GATE_FILE = GATE_DIR / "background_gate.joblib"
GATE_METADATA_FILE = GATE_DIR / "metadata.json"
GATE_PREPROCESSING_FILE = GATE_DIR / "preprocessing_config.json"
SVM_DIR = ROOT / "models" / "svm" / "clean_v1" / "classifier_balanced"
SVM_FILE = SVM_DIR / "svm_model.joblib"
SVM_METADATA_FILE = SVM_DIR / "metadata.json"
SVM_PREPROCESSING_FILE = SVM_DIR / "preprocessing_config.json"
CLASS_MAPPING_FILE = SVM_DIR / "class_mapping.json"
OUTPUT_DIR = ROOT / "reports" / "stage6e"
PILOT_DIR = OUTPUT_DIR / "pilot_30"
FULL_DIR = OUTPUT_DIR / "full_validation"
SMOKE_DIR = OUTPUT_DIR / "smoke_test"

EXPECTED_IMAGES = 355
EXPECTED_GT = 805
EXPECTED_CLASSES = set(range(52))
IOU_THRESHOLD = 0.5
GATE_THRESHOLD = 0.0
FEATURE_SIZE = 32
FEATURE_COUNT = FEATURE_SIZE * FEATURE_SIZE * 3
BACKGROUND_COLUMN = 52
RANDOM_SEED = 42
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
EXPECTED_GATE_PREPROCESSING = {
    **EXPECTED_PREPROCESSING,
    "gate_label_mapping": {"0": "Background", "1": "Sign"},
    "candidate_crop_coordinates": "xywh in original image pixels",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs() -> tuple[
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[int, dict[str, str]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    required = (
        IMAGE_MANIFEST,
        ANNOTATION_MANIFEST,
        DATASET_METADATA,
        HSV_FILE,
        GENERATOR_CONFIG_FILE,
        GENERATOR_SOURCE,
        GATE_FILE,
        GATE_METADATA_FILE,
        GATE_PREPROCESSING_FILE,
        SVM_FILE,
        SVM_METADATA_FILE,
        SVM_PREPROCESSING_FILE,
        CLASS_MAPPING_FILE,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required clean_v1 inputs are missing:\n" + "\n".join(missing))

    dataset_metadata = json.loads(DATASET_METADATA.read_text(encoding="utf-8"))
    if (
        dataset_metadata.get("dataset_version") != "clean_v1"
        or dataset_metadata.get("test_accessed") is not False
        or dataset_metadata.get("group_intersection_train_val") != 0
        or set(dataset_metadata.get("class_ids", [])) != EXPECTED_CLASSES
    ):
        raise ValueError("clean_v1 provenance or split-disjointness check failed.")

    generator_config = json.loads(GENERATOR_CONFIG_FILE.read_text(encoding="utf-8"))
    hsv_hash = sha256_file(HSV_FILE)
    source_hash = sha256_file(GENERATOR_SOURCE)
    if (
        generator_config.get("dataset_version") != "clean_v1"
        or generator_config.get("test_accessed") is not False
        or generator_config.get("geometry") != EXPECTED_GEOMETRY
        or generator_config.get("thresholds_sha256") != hsv_hash
    ):
        raise ValueError("Frozen clean_v1 Candidate Generator configuration failed validation.")
    thresholds_data = yaml.safe_load(HSV_FILE.read_text(encoding="utf-8"))
    if not isinstance(thresholds_data, dict) or set(("red", "yellow", "blue")) - set(thresholds_data):
        raise ValueError("Frozen HSV thresholds are missing a required color group.")
    thresholds = {key: thresholds_data[key] for key in ("red", "yellow", "blue")}

    gate_metadata = json.loads(GATE_METADATA_FILE.read_text(encoding="utf-8"))
    gate_preprocessing = json.loads(GATE_PREPROCESSING_FILE.read_text(encoding="utf-8"))
    if (
        gate_metadata.get("stage") != "stage6d"
        or gate_metadata.get("dataset_version") != "clean_v1"
        or gate_metadata.get("model_sha256") != sha256_file(GATE_FILE)
        or gate_metadata.get("candidate_generator", {}).get("source_sha256") != source_hash
        or gate_metadata.get("candidate_generator", {}).get("thresholds_sha256") != hsv_hash
        or gate_metadata.get("candidate_generator", {}).get("geometry") != EXPECTED_GEOMETRY
        or gate_metadata.get("model_parameters", {}).get("decision_threshold") != GATE_THRESHOLD
        or gate_metadata.get("model_parameters", {}).get("implementation") != "SGDClassifier"
        or gate_metadata.get("model_parameters", {}).get("loss") != "hinge"
        or gate_metadata.get("model_parameters", {}).get("class_weight") != "balanced"
        or gate_metadata.get("training_scope", {}).get("test_accessed") is not False
        or gate_metadata.get("training_scope", {}).get("unknown_images_used") is not False
        or gate_metadata.get("training_scope", {}).get("validation_used_for_fit") is not False
        or gate_preprocessing != EXPECTED_GATE_PREPROCESSING
    ):
        raise ValueError("Background Gate model, provenance, or preprocessing check failed.")

    svm_metadata = json.loads(SVM_METADATA_FILE.read_text(encoding="utf-8"))
    svm_preprocessing = json.loads(SVM_PREPROCESSING_FILE.read_text(encoding="utf-8"))
    if (
        svm_metadata.get("stage") != "stage6c1"
        or svm_metadata.get("dataset_version") != "clean_v1"
        or svm_metadata.get("model_version") != "clean_v1_balanced"
        or svm_metadata.get("model_sha256") != sha256_file(SVM_FILE)
        or svm_metadata.get("model_parameters", {}).get("kernel") != "rbf"
        or svm_metadata.get("model_parameters", {}).get("C") != 1.0
        or svm_metadata.get("model_parameters", {}).get("gamma") != "scale"
        or svm_metadata.get("model_parameters", {}).get("class_weight") != "balanced"
        or svm_metadata.get("training_scope", {}).get("test_accessed") is not False
        or svm_metadata.get("training_scope", {}).get("unknown_images_used") is not False
        or svm_metadata.get("training_scope", {}).get("validation_used_for_fit") is not False
        or svm_preprocessing != EXPECTED_PREPROCESSING
        or svm_metadata.get("preprocessing") != EXPECTED_PREPROCESSING
        or gate_metadata.get("balanced_svm", {}).get("model_sha256")
        != svm_metadata.get("model_sha256")
    ):
        raise ValueError("Balanced SVM model, provenance, or preprocessing check failed.")

    mapping_json = json.loads(CLASS_MAPPING_FILE.read_text(encoding="utf-8"))
    mapping_entries = mapping_json.get("classes", [])
    class_mapping = {
        int(item["class_id"]): {
            "name_vi": str(item["name_vi"]),
            "name_en": str(item["name_en"]),
        }
        for item in mapping_entries
    }
    if set(class_mapping) != EXPECTED_CLASSES or mapping_json.get("class_count") != 52:
        raise ValueError("Balanced SVM class mapping does not contain exactly class IDs 0..51.")

    image_rows: list[dict[str, Any]] = []
    image_by_filename: dict[str, dict[str, Any]] = {}
    seen_filename_split: set[tuple[str, str]] = set()
    image_counts: Counter[str] = Counter()
    for row in read_csv(IMAGE_MANIFEST):
        split = row["split"]
        if split not in {"train", "val"} or row["split_original"] != "train":
            raise ValueError(f"Disallowed split/provenance in clean manifest: {row['filename']}")
        image_counts[split] += 1
        key = (split, row["filename"])
        if key in seen_filename_split:
            raise ValueError(f"Duplicate image manifest entry: {key}")
        seen_filename_split.add(key)
        image_path = (DATASET_DIR / row["image_path"]).resolve()
        expected_dir = (DATASET_DIR / "detection" / "images" / split).resolve()
        if not image_path.is_relative_to(expected_dir):
            raise ValueError(f"Manifest image path escapes clean {split}: {image_path}")
        if split != "val":
            continue
        image = {
            **row,
            "path": image_path,
            "width_int": int(row["width"]),
            "height_int": int(row["height"]),
            "n_bbox_int": int(row["n_bbox"]),
        }
        if image_path.parent != expected_dir or not image_path.is_file():
            raise FileNotFoundError(f"Missing or misplaced clean validation image: {image_path}")
        image_rows.append(image)
        image_by_filename[row["filename"]] = image
    image_rows.sort(key=lambda item: item["filename"])
    if image_counts != Counter({"train": 1839, "val": EXPECTED_IMAGES}):
        raise ValueError(f"Unexpected clean train/validation manifest counts: {dict(image_counts)}")

    annotations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(ANNOTATION_MANIFEST):
        split = row["split"]
        if split not in {"train", "val"}:
            raise ValueError(f"Disallowed annotation split: {split}")
        if split != "val":
            continue
        filename = row["filename"]
        image_row = image_by_filename.get(filename)
        if image_row is None or row["image_path"] != image_row["image_path"]:
            raise ValueError(f"Validation annotation does not match image manifest: {filename}")
        class_id = int(row["class_id"])
        if class_id not in EXPECTED_CLASSES:
            raise ValueError(f"Validation class ID outside 0..51: {class_id}")
        box = {
            "xmin": float(row["xmin"]),
            "ymin": float(row["ymin"]),
            "xmax": float(row["xmax"]),
            "ymax": float(row["ymax"]),
            "class_id": class_id,
        }
        if (
            box["xmax"] <= box["xmin"]
            or box["ymax"] <= box["ymin"]
            or box["xmin"] < 0
            or box["ymin"] < 0
            or box["xmax"] > image_row["width_int"] + 1e-3
            or box["ymax"] > image_row["height_int"] + 1e-3
        ):
            raise ValueError(f"Invalid validation GT coordinates for {filename}: {box}")
        annotations[filename].append(box)
    gt_count = sum(len(annotations[row["filename"]]) for row in image_rows)
    if gt_count != EXPECTED_GT:
        raise ValueError(f"Clean validation GT count={gt_count}, expected {EXPECTED_GT}.")
    if len({box["class_id"] for boxes in annotations.values() for box in boxes}) != 43:
        raise ValueError("Clean validation annotations should cover exactly 43 classes.")
    for image_row in image_rows:
        if len(annotations[image_row["filename"]]) != image_row["n_bbox_int"]:
            raise ValueError(f"GT count differs from image manifest for {image_row['filename']}.")

    gate_model = joblib.load(GATE_FILE)
    svm_model = joblib.load(SVM_FILE)
    if not np.array_equal(np.asarray(gate_model.classes_), np.array([0, 1])):
        raise ValueError("Background Gate class order must be [Background=0, Sign=1].")
    if set(int(value) for value in svm_model.classes_) != EXPECTED_CLASSES:
        raise ValueError("Balanced SVM model classes do not match class IDs 0..51.")
    if getattr(svm_model, "decision_function_shape", None) != "ovr":
        raise ValueError("Balanced SVM decision function must have the frozen OVR shape.")

    return (
        image_rows,
        annotations,
        class_mapping,
        thresholds,
        generator_config,
        gate_metadata,
        svm_metadata,
    )


def iou_xywh(candidate: dict[str, Any], gt: dict[str, Any]) -> float:
    x1, y1 = float(candidate["x"]), float(candidate["y"])
    x2, y2 = x1 + float(candidate["w"]), y1 + float(candidate["h"])
    iw = max(0.0, min(x2, gt["xmax"]) - max(x1, gt["xmin"]))
    ih = max(0.0, min(y2, gt["ymax"]) - max(y1, gt["ymin"]))
    intersection = iw * ih
    candidate_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    gt_area = (gt["xmax"] - gt["xmin"]) * (gt["ymax"] - gt["ymin"])
    union = candidate_area + gt_area - intersection
    return intersection / union if union > 0 else 0.0


def greedy_geometry_match(
    candidates: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
    score_key: str,
) -> dict[int, int]:
    matches: dict[int, int] = {}
    used_gt: set[int] = set()
    ordered = sorted(
        range(len(candidates)),
        key=lambda index: (float(candidates[index][score_key]), -index),
        reverse=True,
    )
    for candidate_index in ordered:
        choices = [
            (iou_xywh(candidates[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in used_gt
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= IOU_THRESHOLD:
            matches[candidate_index] = gt_index
            used_gt.add(gt_index)
    return matches


def greedy_detection_match(
    candidates: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
) -> dict[int, int]:
    matches: dict[int, int] = {}
    used_gt: set[int] = set()
    ordered = sorted(
        [i for i, item in enumerate(candidates) if item.get("predicted_class_id") is not None],
        key=lambda index: (
            float(candidates[index]["svm_decision_score"]),
            -index,
        ),
        reverse=True,
    )
    for candidate_index in ordered:
        predicted_class = int(candidates[candidate_index]["predicted_class_id"])
        choices = [
            (iou_xywh(candidates[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in used_gt and int(gt["class_id"]) == predicted_class
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= IOU_THRESHOLD:
            matches[candidate_index] = gt_index
            used_gt.add(gt_index)
    return matches


def run_image(
    image_row: dict[str, Any],
    gt_boxes: list[dict[str, Any]],
    thresholds: dict[str, Any],
    gate_model: Any,
    svm_model: Any,
    class_mapping: dict[int, dict[str, str]],
) -> dict[str, Any]:
    total_started = time.perf_counter()
    read_started = time.perf_counter()
    image = cv2.imread(str(image_row["path"]), cv2.IMREAD_COLOR)
    read_seconds = time.perf_counter() - read_started
    if image is None or image.size == 0:
        raise OSError(f"Could not decode clean validation image: {image_row['path']}")
    if image.shape[:2] != (image_row["height_int"], image_row["width_int"]):
        raise ValueError(f"Image dimensions differ from manifest: {image_row['filename']}")

    generator_started = time.perf_counter()
    candidates = find_candidates(image, thresholds, **GENERATOR_OPTIONS)
    generator_seconds = time.perf_counter() - generator_started

    feature_started = time.perf_counter()
    features: list[np.ndarray] = []
    for candidate_index, candidate in enumerate(candidates):
        x, y, width, height = (
            int(candidate["x"]),
            int(candidate["y"]),
            int(candidate["w"]),
            int(candidate["h"]),
        )
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > image.shape[1]
            or y + height > image.shape[0]
        ):
            raise ValueError(f"Candidate #{candidate_index} outside image bounds in {image_row['filename']}.")
        crop = image[y:y + height, x:x + width]
        if crop.size == 0:
            raise ValueError(f"Empty candidate crop #{candidate_index} in {image_row['filename']}.")
        feature = preprocess_for_svm(
            crop, size=FEATURE_SIZE, mode="rgb", blur=False, clahe=False
        )
        if feature.shape != (FEATURE_COUNT,) or feature.dtype != np.float32:
            raise ValueError(f"Unexpected feature shape/dtype for {image_row['filename']}.")
        features.append(feature)
    feature_seconds = time.perf_counter() - feature_started

    gate_scores = np.empty(0, dtype=np.float64)
    gate_seconds = 0.0
    if features:
        feature_matrix = np.stack(features).astype(np.float32, copy=False)
        gate_started = time.perf_counter()
        gate_scores = np.asarray(gate_model.decision_function(feature_matrix)).reshape(-1)
        gate_seconds = time.perf_counter() - gate_started
        if len(gate_scores) != len(candidates):
            raise ValueError("Background Gate output count does not match candidate count.")
    else:
        feature_matrix = np.empty((0, FEATURE_COUNT), dtype=np.float32)
    keep_indices = np.flatnonzero(gate_scores >= GATE_THRESHOLD)

    svm_scores = np.empty((0, len(EXPECTED_CLASSES)), dtype=np.float64)
    svm_predictions = np.empty(0, dtype=np.int64)
    svm_seconds = 0.0
    if len(keep_indices):
        kept_features = feature_matrix[keep_indices]
        svm_started = time.perf_counter()
        svm_predictions = np.asarray(svm_model.predict(kept_features), dtype=np.int64)
        svm_scores = np.asarray(svm_model.decision_function(kept_features))
        svm_seconds = time.perf_counter() - svm_started
        if svm_scores.shape != (len(keep_indices), len(EXPECTED_CLASSES)):
            raise ValueError(f"Unexpected Balanced SVM decision output shape: {svm_scores.shape}")
        if not set(int(value) for value in svm_predictions).issubset(EXPECTED_CLASSES):
            raise ValueError("Balanced SVM returned a class ID outside 0..51.")

    candidate_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    svm_position = {int(candidate_index): pos for pos, candidate_index in enumerate(keep_indices)}
    for candidate_index, candidate in enumerate(candidates):
        gate_score = float(gate_scores[candidate_index])
        gate_prediction = int(gate_score >= GATE_THRESHOLD)
        svm_position_for_candidate = svm_position.get(candidate_index)
        predicted_class_id: int | None = None
        svm_decision_score: float | None = None
        if svm_position_for_candidate is not None:
            predicted_class_id = int(svm_predictions[svm_position_for_candidate])
            svm_decision_score = float(
                svm_scores[svm_position_for_candidate, predicted_class_id]
            )
        candidate_row = {
            "candidate_id": candidate_index,
            "x": int(candidate["x"]),
            "y": int(candidate["y"]),
            "w": int(candidate["w"]),
            "h": int(candidate["h"]),
            "x1": int(candidate["x"]),
            "y1": int(candidate["y"]),
            "x2": int(candidate["x"]) + int(candidate["w"]),
            "y2": int(candidate["y"]) + int(candidate["h"]),
            "generator_score": float(candidate["score"]),
            "gate_decision_score": gate_score,
            "gate_prediction": gate_prediction,
            "predicted_class_id": predicted_class_id,
            "predicted_class_name": (
                class_mapping[predicted_class_id]["name_vi"]
                if predicted_class_id is not None
                else ""
            ),
            "svm_decision_score": svm_decision_score,
        }
        candidate_rows.append(candidate_row)
        predictions.append(candidate_row)

    total_seconds = time.perf_counter() - total_started
    return {
        "image_row": image_row,
        "gt_boxes": gt_boxes,
        "candidates": candidate_rows,
        "image_read_seconds": read_seconds,
        "generator_seconds": generator_seconds,
        "feature_preprocessing_seconds": feature_seconds,
        "gate_inference_seconds": gate_seconds,
        "svm_inference_seconds": svm_seconds,
        "total_inference_seconds": total_seconds,
        "predictions": predictions,
    }


def evaluate_image(result: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    candidates = result["candidates"]
    gt_boxes = result["gt_boxes"]
    all_matches = greedy_geometry_match(candidates, gt_boxes, "generator_score")
    gate_candidates = [item for item in candidates if item["gate_prediction"] == 1]
    gate_matches = greedy_geometry_match(gate_candidates, gt_boxes, "gate_decision_score")
    detections = [
        item for item in candidates if item["predicted_class_id"] is not None
    ]
    detection_matches = greedy_detection_match(detections, gt_boxes)
    covered_before = {
        gt_index
        for gt_index, gt in enumerate(gt_boxes)
        if any(iou_xywh(candidate, gt) >= IOU_THRESHOLD for candidate in candidates)
    }
    covered_after_gate = {
        gt_index
        for gt_index, gt in enumerate(gt_boxes)
        if any(iou_xywh(candidate, gt) >= IOU_THRESHOLD for candidate in gate_candidates)
    }
    covered_after_detection = {
        gt_index
        for gt_index, gt in enumerate(gt_boxes)
        if any(
            int(candidate["predicted_class_id"]) == int(gt["class_id"])
            and iou_xywh(candidate, gt) >= IOU_THRESHOLD
            for candidate in detections
        )
    }
    image_row = result["image_row"]
    per_image = {
        "image_name": image_row["filename"],
        "ground_truth": len(gt_boxes),
        "candidate_count": len(candidates),
        "gate_kept_count": len(gate_candidates),
        "gate_removed_count": len(candidates) - len(gate_candidates),
        "prediction_count": len(detections),
        "candidate_matched_count": len(all_matches),
        "candidate_recall": len(all_matches) / len(gt_boxes) if gt_boxes else "N/A",
        "gt_covered_before_gate": len(covered_before),
        "gate_matched_count": len(gate_matches),
        "gate_candidate_recall": len(gate_matches) / len(gt_boxes) if gt_boxes else "N/A",
        "gt_covered_after_gate": len(covered_after_gate),
        "detection_tp": len(detection_matches),
        "detection_fn": len(gt_boxes) - len(detection_matches),
        "detection_fp": len(detections) - len(detection_matches),
        "detection_precision": len(detection_matches) / len(detections) if detections else 0.0,
        "detection_recall": len(detection_matches) / len(gt_boxes) if gt_boxes else "N/A",
        "detection_f1": (
            2 * len(detection_matches) / (len(detections) + len(gt_boxes))
            if len(detections) + len(gt_boxes)
            else 0.0
        ),
        "gt_with_correct_class_detection": len(covered_after_detection),
        "gt_lost_after_gate": len(covered_before - covered_after_gate),
        "gt_missed_by_generator": len(gt_boxes) - len(covered_before),
        "gt_not_detected_end_to_end": len(gt_boxes) - len(detection_matches),
        "image_read_seconds": result["image_read_seconds"],
        "generator_seconds": result["generator_seconds"],
        "feature_preprocessing_seconds": result["feature_preprocessing_seconds"],
        "gate_inference_seconds": result["gate_inference_seconds"],
        "svm_inference_seconds": result["svm_inference_seconds"],
        "total_inference_seconds": result["total_inference_seconds"],
    }
    trace = {
        "candidate_matches": all_matches,
        "gate_matches": gate_matches,
        "detection_matches": detection_matches,
        "covered_before_gate": covered_before,
        "covered_after_gate": covered_after_gate,
        "covered_after_detection": covered_after_detection,
    }
    return per_image, trace


def aggregate_metrics(
    image_results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    evaluated = [(result, *evaluate_image(result)) for result in image_results]
    image_rows = [item[1] for item in evaluated]
    class_counts: dict[int, Counter[str]] = {class_id: Counter() for class_id in EXPECTED_CLASSES}
    confusion = np.zeros((53, 53), dtype=np.int64)

    for result, _, trace in evaluated:
        gt_boxes = result["gt_boxes"]
        detections = [
            item for item in result["candidates"] if item["predicted_class_id"] is not None
        ]
        matches = trace["detection_matches"]
        matched_predictions = set(matches)
        matched_gt = set(matches.values())
        for pred_index, candidate in enumerate(detections):
            class_id = int(candidate["predicted_class_id"])
            class_counts[class_id]["predictions"] += 1
            if pred_index in matched_predictions:
                gt_index = matches[pred_index]
                class_counts[class_id]["tp"] += 1
            else:
                class_counts[class_id]["fp"] += 1
        for gt_index, gt in enumerate(gt_boxes):
            class_id = int(gt["class_id"])
            class_counts[class_id]["ground_truth"] += 1
            if gt_index not in matched_gt:
                class_counts[class_id]["fn"] += 1

        geometry_matches = greedy_geometry_match(
            detections, gt_boxes, "svm_decision_score"
        )
        geometry_pred_matched = set(geometry_matches)
        geometry_gt_matched = set(geometry_matches.values())
        for pred_index, candidate in enumerate(detections):
            pred_class = int(candidate["predicted_class_id"])
            if pred_index in geometry_pred_matched:
                gt_class = int(gt_boxes[geometry_matches[pred_index]]["class_id"])
                confusion[gt_class, pred_class] += 1
            else:
                confusion[BACKGROUND_COLUMN, pred_class] += 1
        for gt_index, gt in enumerate(gt_boxes):
            if gt_index not in geometry_gt_matched:
                confusion[int(gt["class_id"]), BACKGROUND_COLUMN] += 1

    per_class_rows: list[dict[str, Any]] = []
    macro_precision: list[float] = []
    macro_recall: list[float] = []
    macro_f1: list[float] = []
    micro_tp = micro_fp = micro_fn = 0
    for class_id in sorted(EXPECTED_CLASSES):
        counts = class_counts[class_id]
        gt_support = counts["ground_truth"]
        prediction_count = counts["predictions"]
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        if gt_support == 0:
            precision: float | str = "N/A"
            recall: float | str = "N/A"
            f1: float | str = "N/A"
        else:
            precision = tp / prediction_count if prediction_count else 0.0
            recall = tp / gt_support
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            macro_precision.append(float(precision))
            macro_recall.append(float(recall))
            macro_f1.append(float(f1))
        per_class_rows.append({
            "class_id": class_id,
            "name_vi": "",
            "ground_truth": gt_support,
            "predictions": prediction_count,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    micro_precision = micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else 0.0
    micro_recall = micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    class_macro = {
        "macro_precision": float(np.mean(macro_precision)) if macro_precision else 0.0,
        "macro_recall": float(np.mean(macro_recall)) if macro_recall else 0.0,
        "macro_f1": float(np.mean(macro_f1)) if macro_f1 else 0.0,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "tp": micro_tp,
        "fp": micro_fp,
        "fn": micro_fn,
        "predictions": sum(counts["predictions"] for counts in class_counts.values()),
        "images": len(image_results),
        "matched": micro_tp,
        "class_confusion_matrix": confusion,
        "per_class_rows": per_class_rows,
        "image_rows": image_rows,
    }
    return per_class_rows, image_rows, class_macro


def candidate_configuration_metrics(
    results: list[dict[str, Any]],
    stage: str,
) -> dict[str, Any]:
    image_precision: list[float] = []
    image_recall: list[float] = []
    image_f1: list[float] = []
    total_proposals = total_matches = total_gt = 0
    gt_covered = 0
    for result in results:
        candidates = result["candidates"]
        if stage == "B":
            candidates = [item for item in candidates if item["gate_prediction"] == 1]
            score_key = "gate_decision_score"
        else:
            score_key = "generator_score"
        gt_boxes = result["gt_boxes"]
        matches = greedy_geometry_match(candidates, gt_boxes, score_key)
        proposal_count = len(candidates)
        tp = len(matches)
        precision = tp / proposal_count if proposal_count else 0.0
        recall = tp / len(gt_boxes) if gt_boxes else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        image_precision.append(precision)
        image_recall.append(recall)
        image_f1.append(f1)
        total_proposals += proposal_count
        total_matches += tp
        total_gt += len(gt_boxes)
        gt_covered += sum(
            any(iou_xywh(candidate, gt) >= IOU_THRESHOLD for candidate in candidates)
            for gt in gt_boxes
        )
    micro_precision = total_matches / total_proposals if total_proposals else 0.0
    micro_recall = total_matches / total_gt if total_gt else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    return {
        "images": len(results),
        "ground_truth": total_gt,
        "proposals": total_proposals,
        "matched": total_matches,
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": micro_f1,
        "macro_precision": float(np.mean(image_precision)) if image_precision else 0.0,
        "macro_recall": float(np.mean(image_recall)) if image_recall else 0.0,
        "macro_f1": float(np.mean(image_f1)) if image_f1 else 0.0,
        "gt_covered": gt_covered,
        "average_proposals_per_image": total_proposals / len(results) if results else 0.0,
    }


def build_error_cases(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    error_rows: list[dict[str, Any]] = []
    for result in results:
        filename = result["image_row"]["filename"]
        gt_boxes = result["gt_boxes"]
        candidates = result["candidates"]
        detections = [
            item for item in candidates if item["predicted_class_id"] is not None
        ]
        gate_candidates = [
            item for item in candidates if item["gate_prediction"] == 1
        ]
        detection_matches = greedy_detection_match(detections, gt_boxes)
        matched_gt = set(detection_matches.values())

        for gt_index, gt in enumerate(gt_boxes):
            has_generator_candidate = any(
                iou_xywh(candidate, gt) >= IOU_THRESHOLD for candidate in candidates
            )
            has_gate_candidate = any(
                iou_xywh(candidate, gt) >= IOU_THRESHOLD for candidate in gate_candidates
            )
            has_correct_class_candidate = any(
                int(candidate["predicted_class_id"]) == int(gt["class_id"])
                and iou_xywh(candidate, gt) >= IOU_THRESHOLD
                for candidate in detections
            )
            if gt_index in matched_gt:
                continue
            if not has_generator_candidate:
                case_type = "candidate_generator_miss"
            elif not has_gate_candidate:
                case_type = "gate_removed_all_matching_candidates"
            elif not has_correct_class_candidate:
                case_type = "no_correct_class_prediction"
            else:
                case_type = "greedy_matching_conflict"
            max_iou = max(
                (iou_xywh(candidate, gt) for candidate in candidates),
                default=0.0,
            )
            error_rows.append({
                "case_type": case_type,
                "image_name": filename,
                "gt_index": gt_index,
                "class_id": int(gt["class_id"]),
                "candidate_id": "",
                "predicted_class_id": "",
                "max_iou": max_iou,
            })

        for detection_index, candidate in enumerate(detections):
            if detection_index in detection_matches:
                continue
            overlaps = [
                (iou_xywh(candidate, gt), int(gt["class_id"]))
                for gt in gt_boxes
            ]
            max_iou, max_gt_class = max(overlaps, default=(0.0, -1))
            predicted_class_id = int(candidate["predicted_class_id"])
            if max_iou < IOU_THRESHOLD:
                case_type = "unmatched_prediction_unverified"
            elif max_gt_class != predicted_class_id:
                case_type = "wrong_class_prediction"
            else:
                case_type = "duplicate_or_greedy_matching_conflict"
            error_rows.append({
                "case_type": case_type,
                "image_name": filename,
                "gt_index": "",
                "class_id": max_gt_class if max_gt_class >= 0 else "",
                "candidate_id": candidate["candidate_id"],
                "predicted_class_id": predicted_class_id,
                "max_iou": max_iou,
            })
    return error_rows


def font_for_size(size: int) -> ImageFont.FreeTypeFont:
    candidates = (
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    raise FileNotFoundError("No Vietnamese-capable Windows font found (Arial or Segoe UI).")


def draw_result(
    result: dict[str, Any],
    class_mapping: dict[int, dict[str, str]],
    output_path: Path,
    include_gt: bool,
) -> None:
    image = cv2.imread(str(result["image_row"]["path"]), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise OSError(f"Could not decode image for visualization: {result['image_row']['path']}")
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb_image)
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    line_width = max(2, round(min(width, height) / 270))
    font = font_for_size(max(13, min(36, round(min(width, height) / 30))))
    small_font = font_for_size(max(12, min(30, round(min(width, height) / 34))))

    if include_gt:
        for gt_index, gt in enumerate(result["gt_boxes"]):
            box = (
                round(gt["xmin"]),
                round(gt["ymin"]),
                round(gt["xmax"]),
                round(gt["ymax"]),
            )
            draw.rectangle(box, outline=(0, 220, 60), width=line_width)
            label = f"GT {gt['class_id']}: {class_mapping[int(gt['class_id'])]['name_vi']}"
            draw.text((box[0], max(0, box[1] - font.size - 2)), label, fill=(0, 110, 30), font=font)

    detections = [
        item for item in result["candidates"] if item["predicted_class_id"] is not None
    ]
    strict_matches = (
        greedy_detection_match(detections, result["gt_boxes"])
        if include_gt else {}
    )
    matched_prediction_indices = set(strict_matches)
    for item in result["candidates"]:
        if item["predicted_class_id"] is None:
            continue
        x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
        candidate_id = int(item["candidate_id"])
        if not include_gt:
            status = ""
        else:
            detection_index = next(
                index for index, detection in enumerate(detections)
                if int(detection["candidate_id"]) == candidate_id
            )
            if detection_index in matched_prediction_indices:
                status = "đúng"
            else:
                same_class_overlap = any(
                    int(item["predicted_class_id"]) == int(gt["class_id"])
                    and iou_xywh(item, gt) >= IOU_THRESHOLD
                    for gt in result["gt_boxes"]
                )
                wrong_class_overlap = any(
                    int(item["predicted_class_id"]) != int(gt["class_id"])
                    and iou_xywh(item, gt) >= IOU_THRESHOLD
                    for gt in result["gt_boxes"]
                )
                if same_class_overlap:
                    status = "không khớp"
                elif wrong_class_overlap:
                    status = "sai lớp"
                else:
                    status = "không khớp"
        color = (240, 40, 35)
        draw.rectangle((x1, y1, x2, y2), outline=(240, 40, 35), width=line_width)
        class_id = int(item["predicted_class_id"])
        svm_score = float(item["svm_decision_score"])
        label = f"{class_id}: {class_mapping[class_id]['name_vi']} | score={svm_score:.3f}"
        if status:
            label += f" | {status}"
        label_color = {
            "đúng": (0, 150, 45),
            "sai lớp": (235, 125, 0),
            "không khớp": (190, 25, 25),
            "": color,
        }[status]
        label_box = draw.textbbox((0, 0), label, font=small_font)
        label_width = label_box[2] - label_box[0]
        label_height = label_box[3] - label_box[1]
        label_y = max(0, y1 - label_height - 4)
        draw.rectangle(
            (x1, label_y, min(width, x1 + label_width + 6), label_y + label_height + 4),
            fill=label_color,
        )
        draw.text((x1 + 3, label_y + 1), label, fill=(255, 255, 255), font=small_font)

    candidate_count = len(result["candidates"])
    prediction_count = sum(
        item["predicted_class_id"] is not None for item in result["candidates"]
    )
    header = (
        f"{result['image_row']['filename']} | candidates={candidate_count} "
        f"| predictions={prediction_count}"
    )
    draw.rectangle((0, 0, min(width, 700), 28), fill=(20, 20, 20))
    draw.text((6, 3), header, fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def flatten_predictions(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        for item in result["predictions"]:
            rows.append({
                "image_name": result["image_row"]["filename"],
                "candidate_id": item["candidate_id"],
                "x1": item["x1"],
                "y1": item["y1"],
                "x2": item["x2"],
                "y2": item["y2"],
                "gate_decision_score": item["gate_decision_score"],
                "gate_prediction": item["gate_prediction"],
                "predicted_class_id": (
                    item["predicted_class_id"]
                    if item["predicted_class_id"] is not None
                    else ""
                ),
                "predicted_class_name": item["predicted_class_name"],
                "svm_decision_score": (
                    item["svm_decision_score"]
                    if item["svm_decision_score"] is not None
                    else ""
                ),
                "generator_score": item["generator_score"],
            })
    return rows


def make_contact_sheet(paths: list[Path], output_path: Path) -> None:
    columns = 5
    thumb_width = 320
    thumb_height = 180
    title_height = 24
    rows = (len(paths) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * thumb_width, rows * (thumb_height + title_height)),
        (28, 28, 28),
    )
    draw = ImageDraw.Draw(sheet)
    font = font_for_size(15)
    for index, path in enumerate(paths):
        with Image.open(path) as source:
            thumb = source.convert("RGB")
            thumb.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        x = (index % columns) * thumb_width
        y = (index // columns) * (thumb_height + title_height)
        sheet.paste(thumb, (x, y + title_height))
        draw.text((x + 4, y + 3), path.stem, fill=(245, 245, 245), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=88, optimize=True)


def write_visualizations(
    results: list[dict[str, Any]],
    class_mapping: dict[int, dict[str, str]],
    base_dir: Path,
) -> tuple[list[Path], list[Path]]:
    pred_dir = base_dir / "predictions"
    comparison_dir = base_dir / "ground_truth_comparison"
    prediction_paths: list[Path] = []
    comparison_paths: list[Path] = []
    for result in tqdm(results, desc=f"Save visualizations ({base_dir.name})"):
        filename = result["image_row"]["filename"]
        pred_path = pred_dir / filename
        comparison_path = comparison_dir / filename
        draw_result(result, class_mapping, pred_path, include_gt=False)
        draw_result(result, class_mapping, comparison_path, include_gt=True)
        prediction_paths.append(pred_path)
        comparison_paths.append(comparison_path)
    return prediction_paths, comparison_paths


def summarize_rows(results: list[dict[str, Any]]) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]
]:
    per_class, per_image, class_metrics = aggregate_metrics(results)
    for row in per_class:
        row["name_vi"] = ""
    candidate_a = candidate_configuration_metrics(results, "A")
    candidate_b = candidate_configuration_metrics(results, "B")
    return per_class, per_image, {
        "A": candidate_a,
        "B": candidate_b,
        "C": class_metrics,
    }


def metrics_comparison_rows(
    summaries: dict[str, dict[str, Any]],
    runtimes: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config in ("A", "B", "C"):
        summary = summaries[config]
        if config == "C":
            precision = summary["micro_precision"]
            recall = summary["micro_recall"]
            f1 = summary["micro_f1"]
            macro_precision = summary["macro_precision"]
            macro_recall = summary["macro_recall"]
            macro_f1 = summary["macro_f1"]
            proposal_count = summary["predictions"]
            macro_definition = "mean over 43 classes with validation GT"
            average_proposals = summary["predictions"] / summary["images"]
            average_predictions = summary["predictions"] / summary["images"]
        else:
            precision = summary["precision"]
            recall = summary["recall"]
            f1 = summary["f1"]
            macro_precision = summary["macro_precision"]
            macro_recall = summary["macro_recall"]
            macro_f1 = summary["macro_f1"]
            proposal_count = summary["proposals"]
            macro_definition = "mean over validation images; class-agnostic candidate matches"
            average_proposals = summary["average_proposals_per_image"]
            average_predictions = ""
        rows.append({
            "configuration": config,
            "description": {
                "A": "Candidate Generator",
                "B": "Candidate Generator + Background Gate",
                "C": "Candidate Generator + Background Gate + Balanced SVM",
            }[config],
            "proposals_or_predictions": proposal_count,
            "matched_true_positives": summary["matched"] if config != "C" else summary["tp"],
            "precision_micro": precision,
            "recall_micro": recall,
            "f1_micro": f1,
            "precision_macro": macro_precision,
            "recall_macro": macro_recall,
            "f1_macro": macro_f1,
            "macro_definition": macro_definition,
            "average_proposals_per_image": average_proposals,
            "average_predictions_per_image": average_predictions,
            "mean_pipeline_runtime_seconds_per_image": runtimes[config],
        })
    return rows


def write_scope_outputs(
    results: list[dict[str, Any]],
    target_dir: Path,
    class_mapping: dict[int, dict[str, str]],
    make_visuals: bool,
    contact_sheet: bool,
) -> dict[str, Any]:
    target_dir.mkdir(parents=True, exist_ok=True)
    per_class_rows, per_image_rows, summaries = summarize_rows(results)
    for row in per_class_rows:
        row["name_vi"] = class_mapping[int(row["class_id"])]["name_vi"]

    pred_fields = [
        "image_name", "candidate_id", "x1", "y1", "x2", "y2",
        "gate_decision_score", "gate_prediction", "predicted_class_id",
        "predicted_class_name", "svm_decision_score", "generator_score",
    ]
    write_csv(target_dir / "predictions.csv", flatten_predictions(results), pred_fields)
    write_csv(
        target_dir / "per_image_metrics.csv",
        per_image_rows,
        list(per_image_rows[0].keys()) if per_image_rows else ["image_name"],
    )
    write_csv(
        target_dir / "per_class_metrics.csv",
        per_class_rows,
        list(per_class_rows[0].keys()) if per_class_rows else ["class_id"],
    )

    matrix = summaries["C"]["class_confusion_matrix"]
    labels = [str(class_id) for class_id in range(52)] + ["Background"]
    matrix_rows = []
    for true_index, row in enumerate(matrix):
        record: dict[str, Any] = {"true_class_id": labels[true_index]}
        record.update({label: int(row[pred_index]) for pred_index, label in enumerate(labels)})
        matrix_rows.append(record)
    write_csv(
        target_dir / "confusion_matrix.csv",
        matrix_rows,
        ["true_class_id", *labels],
    )

    counts = Counter()
    runtimes = {
        "A": float(np.mean([row["image_read_seconds"] + row["generator_seconds"] for row in per_image_rows])),
        "B": float(np.mean([
            row["image_read_seconds"] + row["generator_seconds"]
            + row["feature_preprocessing_seconds"] + row["gate_inference_seconds"]
            for row in per_image_rows
        ])),
        "C": float(np.mean([row["total_inference_seconds"] for row in per_image_rows])),
    }
    evaluations = [evaluate_image(result) for result in results]
    for result, (_, trace) in zip(results, evaluations, strict=True):
        counts["candidates"] += len(result["candidates"])
        counts["gate_kept"] += sum(item["gate_prediction"] == 1 for item in result["candidates"])
        counts["predictions"] += sum(item["predicted_class_id"] is not None for item in result["candidates"])
        counts["ground_truth"] += len(result["gt_boxes"])
        counts["gt_covered_before"] += len(trace["covered_before_gate"])
        counts["gt_covered_after_gate"] += len(trace["covered_after_gate"])
        counts["detection_tp"] += len(trace["detection_matches"])
    counts["gate_removed"] = counts["candidates"] - counts["gate_kept"]
    comparison_rows = metrics_comparison_rows(summaries, runtimes)
    write_csv(
        target_dir / "metrics_comparison.csv",
        comparison_rows,
        list(comparison_rows[0].keys()),
    )
    runtime_rows = []
    for config in ("A", "B", "C"):
        for component, values in (
            ("image_read", [r["image_read_seconds"] for r in per_image_rows]),
            ("candidate_generator", [r["generator_seconds"] for r in per_image_rows]),
            ("feature_preprocessing", [r["feature_preprocessing_seconds"] for r in per_image_rows]),
            ("background_gate", [r["gate_inference_seconds"] for r in per_image_rows]),
            ("balanced_svm", [r["svm_inference_seconds"] for r in per_image_rows]),
        ):
            included = (
                config == "A" and component in {"image_read", "candidate_generator"}
                or config == "B" and component in {"image_read", "candidate_generator", "feature_preprocessing", "background_gate"}
                or config == "C" and component in {"image_read", "candidate_generator", "feature_preprocessing", "background_gate", "balanced_svm"}
            )
            if included:
                runtime_rows.append({
                    "configuration": config,
                    "component": component,
                    "mean_seconds_per_image": float(np.mean(values)) if values else 0.0,
                    "total_seconds": float(np.sum(values)),
                })
    write_csv(
        target_dir / "runtime_comparison.csv",
        runtime_rows,
        ["configuration", "component", "mean_seconds_per_image", "total_seconds"],
    )
    error_rows = build_error_cases(results)
    write_csv(
        target_dir / "error_cases.csv",
        error_rows,
        ["case_type", "image_name", "gt_index", "class_id", "candidate_id", "predicted_class_id", "max_iou"],
    )
    error_counts = Counter(row["case_type"] for row in error_rows)

    if make_visuals:
        pred_paths, comparison_paths = write_visualizations(
            results, class_mapping, target_dir
        )
        if contact_sheet:
            make_contact_sheet(pred_paths, target_dir / "contact_sheet.jpg")
    else:
        pred_paths, comparison_paths = [], []

    return {
        "summaries": summaries,
        "counts": dict(counts),
        "runtimes": runtimes,
        "per_image_rows": per_image_rows,
        "per_class_rows": per_class_rows,
        "prediction_paths": pred_paths,
        "comparison_paths": comparison_paths,
        "error_counts": dict(error_counts),
    }


def selection_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"image_name": result["image_row"]["filename"]} for result in results]


def write_pilot_report(summary: dict[str, Any], output_path: Path) -> None:
    counts = summary["counts"]
    detections = summary["summaries"]["C"]
    text = [
        "# Stage 6E — Pilot 30 ảnh clean validation",
        "",
        "- Chọn ngẫu nhiên cố định bằng `random.Random(42)` từ danh sách tên ảnh validation đã sắp xếp.",
        "- Kết quả chỉ xác nhận tích hợp và hiệu năng sơ bộ; không dùng để chọn model hay threshold.",
        "- SVM score là decision score, không phải xác suất.",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---:|",
        f"| Ảnh | {summary['image_count']} |",
        f"| Candidate ban đầu | {counts['candidates']} |",
        f"| Gate giữ lại | {counts['gate_kept']} |",
        f"| Gate loại | {counts['gate_removed']} |",
        f"| Prediction từ Balanced SVM | {counts['predictions']} |",
        f"| Detection TP / FP / FN | {detections['tp']} / {detections['fp']} / {detections['fn']} |",
        f"| Micro precision / recall / F1 | {detections['micro_precision']:.4f} / {detections['micro_recall']:.4f} / {detections['micro_f1']:.4f} |",
        "",
        "## Thời gian trung bình mỗi ảnh",
        "",
        "| Công đoạn | Giây/ảnh |",
        "|---|---:|",
    ]
    for label, key in (
        ("Đọc ảnh", "image_read_seconds"),
        ("Candidate Generator", "generator_seconds"),
        ("Preprocessing crop", "feature_preprocessing_seconds"),
        ("Background Gate", "gate_inference_seconds"),
        ("Balanced SVM", "svm_inference_seconds"),
        ("Tổng inference", "total_inference_seconds"),
    ):
        mean = float(np.mean([row[key] for row in summary["per_image_rows"]]))
        text.append(f"| {label} | {mean:.6f} |")
    text += [
        "",
        "Không có lỗi kỹ thuật làm dừng pilot. Các file CSV và visualization pilot nằm trong thư mục này.",
        "",
    ]
    output_path.write_text("\n".join(text), encoding="utf-8")


def write_final_report(
    full: dict[str, Any],
    pilot: dict[str, Any],
    gate_metadata: dict[str, Any],
    svm_metadata: dict[str, Any],
    output_path: Path,
) -> None:
    counts = full["counts"]
    metrics = full["summaries"]
    candidate_a, candidate_b, detection = metrics["A"], metrics["B"], metrics["C"]
    total_images = max(1, len(full["per_image_rows"]))
    gate_reduction = counts["gate_removed"] / counts["candidates"] if counts["candidates"] else 0.0
    lost_gt = counts["gt_covered_before"] - counts["gt_covered_after_gate"]
    mean_total = full["runtimes"]["C"]
    error_summary = "; ".join(
        f"{case_type}: {count}"
        for case_type, count in sorted(full["error_counts"].items())
    ) or "none"
    common = [
        "# Stage 6E — Traditional ML End-to-End Detection",
        "",
        "## Phạm vi và tính toàn vẹn",
        "",
        "- Inference/evaluation chỉ chạy trên 355 ảnh clean validation; không truy cập test hoặc unknown.",
        "- Không huấn luyện, HPO, thay đổi model, HSV threshold, geometry, gate threshold hay kiến trúc.",
        "- Balanced SVM decision score được dùng để xếp hạng detection; đây không phải xác suất.",
        "- Matching dùng greedy one-to-one, IoU ≥ 0,5. Config A/B class-agnostic; Config C yêu cầu class trùng GT.",
        "- Score để xếp thứ tự: A dùng Candidate Generator `score`, B dùng Gate decision score, C dùng OVR SVM decision score của class được dự đoán; tie-break theo candidate index.",
        "- Không áp dụng NMS lần hai sau classifier; Candidate Generator đã chạy NMS theo cấu hình frozen.",
        "- Ảnh đối chiếu: GT màu xanh lá; prediction box màu đỏ; nhãn trạng thái phân biệt đúng, sai lớp và không khớp.",
        "- Macro A/B là mean theo ảnh; macro C là mean theo 43 lớp có GT. Chín lớp không có validation GT được ghi N/A.",
        "- Confusion matrix là 53×53 (52 lớp + Background), ghép theo hình học class-agnostic để thể hiện nhầm lớp và miss.",
        "",
        "## Kết quả tổng thể",
        "",
        "| Giai đoạn | Count |",
        "|---|---:|",
        f"| Ảnh clean validation | {total_images} |",
        f"| GT boxes | {counts['ground_truth']} |",
        f"| Candidate Generator proposals | {counts['candidates']} |",
        f"| Candidate được Gate giữ | {counts['gate_kept']} |",
        f"| Candidate bị Gate loại | {counts['gate_removed']} ({gate_reduction:.1%}) |",
        f"| Prediction của Balanced SVM | {counts['predictions']} |",
        f"| Candidate recall trước Gate (greedy TP / GT) | {candidate_a['recall']:.4f} |",
        f"| Candidate recall sau Gate (greedy TP / GT) | {candidate_b['recall']:.4f} |",
        f"| GT coverage trước Gate (ít nhất một proposal IoU≥0,5) | {counts['gt_covered_before']}/{counts['ground_truth']} |",
        f"| GT coverage sau Gate | {counts['gt_covered_after_gate']}/{counts['ground_truth']} |",
        f"| GT mất do Gate trong nhóm đã có proposal | {lost_gt} |",
        f"| End-to-end detection TP / FP / FN | {detection['tp']} / {detection['fp']} / {detection['fn']} |",
        f"| End-to-end micro Precision / Recall / F1 | {detection['micro_precision']:.4f} / {detection['micro_recall']:.4f} / {detection['micro_f1']:.4f} |",
        f"| End-to-end macro Precision / Recall / F1 (43 lớp có GT) | {detection['macro_precision']:.4f} / {detection['macro_recall']:.4f} / {detection['macro_f1']:.4f} |",
        f"| Candidate proposals / ảnh (trước → sau Gate) | {counts['candidates']/total_images:.2f} → {counts['gate_kept']/total_images:.2f} |",
        f"| Balanced SVM predictions / ảnh | {counts['predictions']/total_images:.2f} |",
        f"| Tổng inference trung bình / ảnh | {mean_total:.6f} s |",
        "",
        "### So sánh ba cấu hình",
        "",
        "| Cấu hình | Proposals/predictions | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comparison_rows = metrics_comparison_rows(metrics, full["runtimes"])
    for row in comparison_rows:
        common.append(
            f"| {row['configuration']} — {row['description']} | "
            f"{row['proposals_or_predictions']} | {row['precision_micro']:.4f} | "
            f"{row['recall_micro']:.4f} | {row['f1_micro']:.4f} | "
            f"{row['precision_macro']:.4f} | {row['recall_macro']:.4f} | "
            f"{row['f1_macro']:.4f} |"
        )
    common += [
        "",
        "Macro A/B được tính theo ảnh cho matching class-agnostic; macro C được tính theo lớp có GT. Không so sánh trực tiếp các macro khác định nghĩa.",
        "",
        "## Thời gian mỗi ảnh",
        "",
        "| Công đoạn | Giây/ảnh trung bình |",
        "|---|---:|",
    ]
    for label, key in (
        ("Đọc ảnh", "image_read_seconds"),
        ("Candidate Generator", "generator_seconds"),
        ("Preprocessing candidate crops", "feature_preprocessing_seconds"),
        ("Background Gate", "gate_inference_seconds"),
        ("Balanced SVM", "svm_inference_seconds"),
        ("Tổng pipeline", "total_inference_seconds"),
    ):
        common.append(
            f"| {label} | {np.mean([row[key] for row in full['per_image_rows']]):.6f} |"
        )
    common += [
        "",
        "## Chẩn đoán lỗi",
        "",
        f"- Candidate Generator không tạo proposal phù hợp cho {counts['ground_truth'] - counts['gt_covered_before']} GT.",
        f"- Gate loại proposal duy nhất cho {lost_gt} GT đã được Candidate Generator bao phủ.",
        f"- End-to-end chưa detect đúng class cho {detection['fn']} GT (bao gồm GT bị miss ở generator, gate hoặc sai class).",
        f"- Phân loại các error case được ghi trong `full_validation/error_cases.csv`: {error_summary}.",
        "- False positive tính theo matching với annotation; proposal chưa match không được xem là false positive đã xác minh vì annotation có thể chưa đầy đủ.",
        "- Các class không có validation GT: 20, 21, 27, 29, 33, 42, 44, 48, 51; không diễn giải metric của các class này.",
        "",
        "## Kết luận",
        "",
        "1. **Pipeline ổn định:** smoke test 5 ảnh, pilot 30 ảnh và full validation 355 ảnh chạy hết; model/config/hash/class mapping/preprocessing được kiểm tra trước inference.",
        f"2. Candidate Generator đề xuất {counts['candidates']} vùng; greedy candidate recall micro là {candidate_a['recall']:.1%}.",
        f"3. Background Gate giảm số proposal {gate_reduction:.1%}; mất {lost_gt} GT vốn có proposal. Các GT không có proposal từ generator không thể được khôi phục.",
        f"4. Balanced SVM tạo {counts['predictions']} class predictions; end-to-end có {detection['tp']} detection đúng trên {counts['ground_truth']} GT.",
        f"5. End-to-end micro F1={detection['micro_f1']:.4f}; kết quả chỉ áp dụng cho clean validation, không chứng minh tổng quát hóa trên dữ liệu độc lập.",
        "6. **Demo:** phù hợp để demo kỹ thuật có kiểm soát trên ảnh validation hoặc ảnh minh họa đã được phép, nhưng cần nêu rõ các giới hạn recall/false positives; chưa nên trình bày như hệ thống detection hoàn thiện.",
        "7. Trước Stage 7 YOLO, giữ nguyên các artifact Traditional ML làm baseline; không tuning theo validation nếu chưa thiết kế phase riêng. Với YOLO, dùng split/provenance clean tương ứng và đánh giá độc lập, đồng thời ghi rõ 9 lớp validation thiếu GT.",
        "",
        "### Phân biệt chất lượng từng thành phần",
        "",
        f"- Candidate Generator: recall micro {candidate_a['recall']:.4f}; đây là trần coverage trước Gate/Classifer.",
        f"- Background Gate: {counts['gate_kept']}/{counts['candidates']} proposal còn lại; coverage GT giảm từ {counts['gt_covered_before']} xuống {counts['gt_covered_after_gate']}.",
        f"- Balanced SVM crop classifier: chỉ chạy trên {counts['predictions']} proposal gate-pass; end-to-end TP {detection['tp']} không đồng nghĩa với crop classification accuracy.",
        f"- Detection end-to-end: precision {detection['micro_precision']:.4f}, recall {detection['micro_recall']:.4f}, F1 {detection['micro_f1']:.4f}, IoU≥0,5 và class-match.",
        "",
        "## Reproducibility",
        "",
        f"- Seed pilot: {RANDOM_SEED}; {pilot['image_count']} ảnh trong `pilot_30/pilot_30_image_list.csv`.",
        f"- Candidate Generator source SHA-256: `{sha256_file(GENERATOR_SOURCE)}`.",
        f"- HSV thresholds SHA-256: `{sha256_file(HSV_FILE)}`.",
        f"- Background Gate SHA-256: `{gate_metadata['model_sha256']}`.",
        f"- Balanced SVM SHA-256: `{svm_metadata['model_sha256']}`.",
        "- Chỉ dùng Candidate Generator HSV clean_v1 đã freeze; morphology/geometry/NMS và decision threshold không đổi.",
        "",
        "## Artifacts",
        "",
        "- `smoke_test/`: smoke test, model reload/prediction consistency.",
        "- `pilot_30/`: danh sách ảnh, prediction CSV, metrics, visualizations và contact sheet.",
        "- `full_validation/`: prediction/GT comparison cho toàn bộ validation, confusion matrix, class/image metrics, error cases, runtime và contact sheet.",
        "",
        "Không chạy training, HPO, inference trên test/unknown hoặc Stage 7 trong phase này.",
        "",
    ]
    output_path.write_text("\n".join(common), encoding="utf-8")


def main() -> None:
    (
        image_rows,
        annotations,
        class_mapping,
        thresholds,
        generator_config,
        gate_metadata,
        svm_metadata,
    ) = validate_inputs()
    if len(image_rows) != EXPECTED_IMAGES or sum(len(annotations[row["filename"]]) for row in image_rows) != EXPECTED_GT:
        raise AssertionError("Validation image/GT counts changed after input validation.")

    gate_model = joblib.load(GATE_FILE)
    svm_model = joblib.load(SVM_FILE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (SMOKE_DIR, PILOT_DIR, FULL_DIR):
        path.mkdir(parents=True, exist_ok=True)

    smoke_images = image_rows[:5]
    smoke_results = [
        run_image(
            row, annotations[row["filename"]], thresholds,
            gate_model, svm_model, class_mapping,
        )
        for row in tqdm(smoke_images, desc="Stage 6E smoke test")
    ]
    if len(smoke_results) != 5:
        raise AssertionError("Smoke test did not run on exactly five clean validation images.")

    first_prediction = next(
        (
            item for result in smoke_results for item in result["candidates"]
            if item["predicted_class_id"] is not None
        ),
        None,
    )
    if first_prediction is None:
        raise RuntimeError("Smoke test produced no gate-passed SVM prediction to verify reload.")
    first_result = next(
        result for result in smoke_results
        if first_prediction in result["candidates"]
    )
    sample_candidate = first_prediction
    sample_image = cv2.imread(str(first_result["image_row"]["path"]), cv2.IMREAD_COLOR)
    crop = sample_image[
        sample_candidate["y"]:sample_candidate["y"] + sample_candidate["h"],
        sample_candidate["x"]:sample_candidate["x"] + sample_candidate["w"],
    ]
    sample_features = preprocess_for_svm(crop, size=FEATURE_SIZE, mode="rgb")
    reloaded_gate = joblib.load(GATE_FILE)
    reloaded_svm = joblib.load(SVM_FILE)
    original_gate_score = float(gate_model.decision_function(sample_features.reshape(1, -1))[0])
    reloaded_gate_score = float(reloaded_gate.decision_function(sample_features.reshape(1, -1))[0])
    original_class = int(svm_model.predict(sample_features.reshape(1, -1))[0])
    reloaded_class = int(reloaded_svm.predict(sample_features.reshape(1, -1))[0])
    if (
        not np.isclose(original_gate_score, reloaded_gate_score, rtol=0.0, atol=1e-7)
        or original_class != reloaded_class
        or original_class != int(sample_candidate["predicted_class_id"])
    ):
        raise RuntimeError("Reloaded model prediction/score differs from the inference model.")

    smoke_dir = SMOKE_DIR / "predictions"
    for result in smoke_results:
        draw_result(result, class_mapping, smoke_dir / result["image_row"]["filename"], False)
    smoke_rows = flatten_predictions(smoke_results)
    write_csv(
        SMOKE_DIR / "predictions.csv",
        smoke_rows,
        [
            "image_name", "candidate_id", "x1", "y1", "x2", "y2",
            "gate_decision_score", "gate_prediction", "predicted_class_id",
            "predicted_class_name", "svm_decision_score", "generator_score",
        ],
    )
    write_csv(
        SMOKE_DIR / "smoke_image_list.csv",
        selection_rows(smoke_results),
        ["image_name"],
    )
    write_json(SMOKE_DIR / "model_reload_check.json", {
        "passed": True,
        "gate_score_original": original_gate_score,
        "gate_score_reloaded": reloaded_gate_score,
        "svm_class_original": original_class,
        "svm_class_reloaded": reloaded_class,
        "gate_model_sha256": sha256_file(GATE_FILE),
        "svm_model_sha256": sha256_file(SVM_FILE),
    })

    rng = random.Random(RANDOM_SEED)
    pilot_names = set(rng.sample([row["filename"] for row in image_rows], 30))
    pilot_rows = [row for row in image_rows if row["filename"] in pilot_names]
    pilot_results = [
        run_image(
            row, annotations[row["filename"]], thresholds,
            gate_model, svm_model, class_mapping,
        )
        for row in tqdm(pilot_rows, desc="Stage 6E pilot (30 images)")
    ]
    write_csv(
        PILOT_DIR / "pilot_30_image_list.csv",
        selection_rows(pilot_results),
        ["image_name"],
    )
    pilot_summary = write_scope_outputs(
        pilot_results, PILOT_DIR, class_mapping, make_visuals=True, contact_sheet=True
    )
    pilot_summary["image_count"] = len(pilot_results)
    write_pilot_report(pilot_summary, PILOT_DIR / "pilot_report.md")

    full_results = [
        run_image(
            row, annotations[row["filename"]], thresholds,
            gate_model, svm_model, class_mapping,
        )
        for row in tqdm(image_rows, desc="Stage 6E full clean validation")
    ]
    full_summary = write_scope_outputs(
        full_results, FULL_DIR, class_mapping, make_visuals=True, contact_sheet=True
    )
    full_summary["image_count"] = len(full_results)
    write_csv(
        FULL_DIR / "full_validation_image_list.csv",
        selection_rows(full_results),
        ["image_name"],
    )

    write_final_report(
        full_summary, pilot_summary, gate_metadata, svm_metadata,
        OUTPUT_DIR / "stage6e_report.md",
    )
    write_json(OUTPUT_DIR / "run_metadata.json", {
        "stage": "stage6e",
        "dataset_version": "clean_v1",
        "validation_images": len(full_results),
        "validation_ground_truth_boxes": sum(len(result["gt_boxes"]) for result in full_results),
        "test_accessed": False,
        "unknown_images_accessed": False,
        "training_performed": False,
        "hpo_performed": False,
        "random_seed": RANDOM_SEED,
        "iou_threshold": IOU_THRESHOLD,
        "gate_decision_threshold": GATE_THRESHOLD,
        "candidate_generator_source_sha256": sha256_file(GENERATOR_SOURCE),
        "hsv_thresholds_sha256": sha256_file(HSV_FILE),
        "background_gate_sha256": sha256_file(GATE_FILE),
        "balanced_svm_sha256": sha256_file(SVM_FILE),
        "pilot_images": 30,
        "smoke_images": 5,
        "full_images": len(full_results),
        "candidate_generator_config_sha256": sha256_file(GENERATOR_CONFIG_FILE),
        "candidate_generator_geometry": generator_config["geometry"],
        "confusion_matrix_shape": [53, 53],
        "decision_scores_are_probabilities": False,
        "ranking_scores": {
            "A": "Candidate Generator score",
            "B": "Background Gate decision_function score",
            "C": "Balanced SVM OVR score at predicted class",
            "tie_break": "ascending candidate index",
        },
    })
    print(f"Stage 6E complete: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""Evaluate the fixed Stage 4 baseline gate and Stage 6B classifier on val only."""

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
import yaml
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts" / "classical_cv"
for directory in (SRC_DIR, SCRIPTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_image_processing as pipeline
from image_processing import find_candidates


REPORT_DIR = ROOT / "reports" / "stage6b"
MODEL_DIR = ROOT / "models" / "svm" / "_legacy" / "stage6b_pre_clean"
PILOT_DATA_DIR = ROOT / "data" / "processed" / "flatten_v2" / "pilot"
VAL_IMAGE_DIR = ROOT / "data" / "processed" / "detection" / "images" / "val"
ANNOTATIONS_FILE = ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv"
CLASS_MAPPING_FILE = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
HSV_FILE = ROOT / "models" / "svm" / "_legacy" / "pilot" / "hsv_thresholds.yaml"
PILOT_SUMMARY = (
    ROOT / "reports" / "classical_cv" / "flatten_v2" / "pilot" / "run_summary.json"
)
STAGE4_PER_IMAGE = ROOT / "reports" / "stage4" / "pilot_batch" / "detection_per_image.csv"
STAGE4_PILOT_SUMMARY = ROOT / "reports" / "stage4" / "pilot_batch" / "pilot_summary.json"
STAGE5_PER_IMAGE = ROOT / "reports" / "stage5" / "baseline" / "per_image.csv"
STAGE5_SUMMARY = ROOT / "reports" / "stage5" / "baseline" / "baseline_summary.json"
STAGE6_INFERENCE_ROOT = ROOT / "reports" / "stage6" / "inference_20261105_195351"
STAGE6_METADATA = STAGE6_INFERENCE_ROOT / "inference_metadata.json"
STAGE6_BASELINE_PREDICTIONS = (
    STAGE6_INFERENCE_ROOT / "inference" / "baseline" / "candidate_predictions.csv"
)
STAGE6_BASELINE_DETECTIONS = (
    STAGE6_INFERENCE_ROOT / "inference" / "baseline" / "detections.csv"
)
STAGE6B_INTEGRITY = REPORT_DIR / "crop_integrity.csv"
STAGE6B_SEARCH_METADATA = MODEL_DIR / "svm_search_metadata.json"
STAGE6B_SELECTED_CONFIG = MODEL_DIR / "svm_selected_config.json"
STAGE6B_SELECTED_MODEL = MODEL_DIR / "svm_selected_model.joblib"
STAGE6B_CLASSIFIER_MAPPING = MODEL_DIR / "class_mapping.json"
STAGE6B_PREPROCESSING = MODEL_DIR / "preprocessing_config.json"
STAGE4_CANDIDATE_MODEL = (
    ROOT / "models" / "svm" / "_legacy" / "stage4_pilot" / "candidate_svm.joblib"
)
STAGE4_CANDIDATE_CONFIG = (
    ROOT / "models" / "svm" / "_legacy" / "stage4_pilot" / "candidate_config.json"
)
OUTPUT_FILES = {
    "comparison": REPORT_DIR / "detection_comparison.csv",
    "per_image": REPORT_DIR / "detection_per_image.csv",
    "timing": REPORT_DIR / "timing_comparison.csv",
    "predictions": REPORT_DIR / "detection_candidate_predictions.csv",
    "errors": REPORT_DIR / "detection_error_analysis.csv",
    "metadata": REPORT_DIR / "detection_evaluation_metadata.json",
    "report": REPORT_DIR / "detection_evaluation_report.md",
}
CLASS_IDS = set(range(52))
BACKGROUND_ID = 52
IOU_THRESHOLD = 0.5
NMS_THRESHOLD = 0.45
PILOT_COUNT = 30
VAL_COUNT = 456


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON phải chứa object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs() -> dict[str, Any]:
    required = (
        PILOT_SUMMARY,
        STAGE4_PER_IMAGE,
        STAGE4_PILOT_SUMMARY,
        STAGE5_PER_IMAGE,
        STAGE5_SUMMARY,
        STAGE6_METADATA,
        STAGE6_BASELINE_PREDICTIONS,
        STAGE6_BASELINE_DETECTIONS,
        STAGE6B_INTEGRITY,
        STAGE6B_SEARCH_METADATA,
        STAGE6B_SELECTED_CONFIG,
        STAGE6B_SELECTED_MODEL,
        STAGE6B_CLASSIFIER_MAPPING,
        STAGE6B_PREPROCESSING,
        STAGE4_CANDIDATE_MODEL,
        STAGE4_CANDIDATE_CONFIG,
        ANNOTATIONS_FILE,
        CLASS_MAPPING_FILE,
        HSV_FILE,
        VAL_IMAGE_DIR,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Thiếu artifact cần thiết:\n" + "\n".join(missing))
    existing = [str(path) for path in OUTPUT_FILES.values() if path.exists()]
    if existing:
        raise FileExistsError("Không ghi đè kết quả detection đã có:\n" + "\n".join(existing))

    pilot_summary = read_json(PILOT_SUMMARY)
    stage4_summary = read_json(STAGE4_PILOT_SUMMARY)
    stage5_summary = read_json(STAGE5_SUMMARY)
    stage6_metadata = read_json(STAGE6_METADATA)
    search_metadata = read_json(STAGE6B_SEARCH_METADATA)
    if (
        pilot_summary.get("images_processed") != {"train": 100, "val": 30}
        or pilot_summary.get("test_accessed") is not False
    ):
        raise ValueError("Stage 4 pilot source summary không xác nhận 100/30 và no-test.")
    if stage4_summary.get("test_accessed") is not False or stage4_summary.get("model_changed") is not False:
        raise ValueError("Stage 4 batch pilot scope/model integrity check thất bại.")
    if stage5_summary.get("test_accessed") is not False:
        raise ValueError("Stage 5 baseline không xác nhận no-test.")
    if (
        stage6_metadata.get("images") != PILOT_COUNT
        or stage6_metadata.get("test_accessed") is not False
        or stage6_metadata.get("consistency_checks_passed") is not True
        or stage6_metadata.get("baseline_config", {}).get("nms_iou_threshold") != NMS_THRESHOLD
    ):
        raise ValueError("Stage 6 inference pilot/config/consistency metadata không hợp lệ.")
    if (
        search_metadata.get("validation_used_for_fit") is not False
        or search_metadata.get("test_accessed") is not False
        or search_metadata.get("training_samples") != 5903
    ):
        raise ValueError("Stage 6B search scope/fit metadata không hợp lệ.")

    class_mapping = pd.read_csv(
        CLASS_MAPPING_FILE,
        encoding="utf-8-sig",
        usecols=["class_id", "name_vi", "name_en"],
    )
    class_mapping["class_id"] = pd.to_numeric(
        class_mapping["class_id"], errors="raise"
    ).astype(int)
    if set(class_mapping.class_id) != CLASS_IDS:
        raise ValueError("Class mapping nguồn không có đủ class ID 0..51.")
    classifier_mapping = read_json(STAGE6B_CLASSIFIER_MAPPING)
    if {int(item["class_id"]) for item in classifier_mapping.get("classes", [])} != CLASS_IDS:
        raise ValueError("Stage 6B model class mapping không khớp 52 class ID.")
    if classifier_mapping.get("background") is not None:
        raise ValueError("Stage 6B classifier không được tự gán class background.")

    source_config = read_json(STAGE4_CANDIDATE_CONFIG)
    if (
        source_config.get("background_class_id") != BACKGROUND_ID
        or source_config.get("preprocessing", {}).get("name") != "rgb_32"
        or source_config.get("preprocessing", {}).get("size") != 32
        or source_config.get("preprocessing", {}).get("mode") != "rgb"
        or source_config.get("preprocessing", {}).get("pca")
        or source_config.get("preprocessing", {}).get("scaler")
    ):
        raise ValueError("Stage 4 candidate gate không đúng cấu hình RGB 32 / background 52.")
    selected_config = read_json(STAGE6B_SELECTED_CONFIG)
    if (
        selected_config.get("kernel") != "rbf"
        or float(selected_config.get("C", 0)) != 10.0
        or selected_config.get("gamma") != "scale"
        or selected_config.get("class_weight") != "balanced"
    ):
        raise ValueError("Stage 6B selected model/config khác xác nhận coarse-selected C=10.")

    thresholds_data = yaml.safe_load(HSV_FILE.read_text(encoding="utf-8"))
    thresholds = thresholds_data.get("thresholds", thresholds_data)
    if not isinstance(thresholds, dict) or set(("red", "blue", "yellow")) - set(thresholds):
        raise ValueError("HSV baseline thiếu red/blue/yellow.")

    image_names = sorted(
        path.name
        for path in VAL_IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg"
    )
    if len(image_names) != VAL_COUNT or len(set(image_names)) != VAL_COUNT:
        raise ValueError(f"Validation image directory phải có đúng {VAL_COUNT} ảnh JPG.")
    pilot_source = pd.read_csv(
        PILOT_DATA_DIR / "selected_source_images.csv",
        encoding="utf-8-sig",
        usecols=["filename", "split"],
    )
    pilot_names = pilot_source.loc[
        pilot_source["split"] == "val", "filename"
    ].astype(str).tolist()
    if len(pilot_names) != PILOT_COUNT or len(set(pilot_names)) != PILOT_COUNT:
        raise ValueError("Danh sách Stage 4 validation pilot không có đúng 30 ảnh duy nhất.")
    missing_pilot = set(pilot_names) - set(image_names)
    if missing_pilot:
        raise ValueError(f"Pilot image không có trong validation image directory: {sorted(missing_pilot)}")

    stage4_per_image = pd.read_csv(STAGE4_PER_IMAGE, encoding="utf-8-sig")
    stage5_per_image = pd.read_csv(STAGE5_PER_IMAGE, encoding="utf-8-sig")
    stage6_candidates = pd.read_csv(STAGE6_BASELINE_PREDICTIONS, encoding="utf-8-sig")
    stage6_detections = pd.read_csv(STAGE6_BASELINE_DETECTIONS, encoding="utf-8-sig")
    for label, frame in (
        ("Stage 4", stage4_per_image),
        ("Stage 5", stage5_per_image),
        ("Stage 6 candidates", stage6_candidates),
        ("Stage 6 detections", stage6_detections),
    ):
        if set(frame.filename.astype(str)) != set(pilot_names):
            raise ValueError(f"{label} per-image filenames không khớp pilot 30 ảnh.")
    stage4_per_image = stage4_per_image.set_index("filename")
    stage5_per_image = stage5_per_image.set_index("filename")
    return {
        "image_names": image_names,
        "pilot_names": pilot_names,
        "thresholds": thresholds,
        "source_config": source_config,
        "selected_config": selected_config,
        "stage4_summary": stage4_summary,
        "stage6_metadata": stage6_metadata,
        "stage4_per_image": stage4_per_image,
        "stage5_per_image": stage5_per_image,
        "stage6_candidates": stage6_candidates,
        "stage6_detections": stage6_detections,
        "class_mapping": class_mapping.sort_values("class_id").reset_index(drop=True),
    }


def load_selected_annotations(filenames: set[str]) -> dict[str, list[dict[str, Any]]]:
    annotations = {filename: [] for filename in filenames}
    with ANNOTATIONS_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"filename", "class_id", "xmin", "ymin", "xmax", "ymax"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("annotations_fixed.csv thiếu trường bbox.")
        for row in reader:
            filename = row["filename"]
            if filename not in annotations:
                continue
            class_id = int(row["class_id"])
            if class_id not in CLASS_IDS:
                raise ValueError(f"Annotation class ID không hợp lệ: {class_id}")
            annotations[filename].append({
                "filename": filename,
                "class_id": class_id,
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
            })
    return annotations


def to_xywh(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "x": row["xmin"],
            "y": row["ymin"],
            "w": row["xmax"] - row["xmin"],
            "h": row["ymax"] - row["ymin"],
            "class_id": row["class_id"],
        }
        for row in rows
    ]


def geometric_match(
    proposals: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
) -> dict[int, int]:
    matched: dict[int, int] = {}
    used_gt: set[int] = set()
    for candidate_index in sorted(
        range(len(proposals)), key=lambda index: proposals[index]["score"], reverse=True
    ):
        choices = [
            (pipeline.iou_xywh(proposals[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in used_gt
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= IOU_THRESHOLD:
            matched[candidate_index] = gt_index
            used_gt.add(gt_index)
    return matched


def load_models() -> dict[str, Any]:
    stage4_model = joblib.load(STAGE4_CANDIDATE_MODEL)
    stage4_classes = set(int(class_id) for class_id in stage4_model.classes_)
    if stage4_classes != set(range(53)):
        raise ValueError("Stage 4 candidate gate không có đúng 53 class ID 0..52.")
    stage4_config = read_json(STAGE4_CANDIDATE_CONFIG)
    candidate_variant = stage4_config["preprocessing"]
    stage4_hash = sha256_file(STAGE4_CANDIDATE_MODEL)
    expected_stage4_hash = read_json(STAGE6_METADATA).get("model_sha256")
    if stage4_hash != expected_stage4_hash:
        raise ValueError("Stage 4 candidate model hash khác model dùng ở Stage 6 pilot.")

    selected_model = joblib.load(STAGE6B_SELECTED_MODEL)
    if (
        set(int(class_id) for class_id in selected_model.classes_) != CLASS_IDS
        or selected_model.n_features_in_ != 3072
    ):
        raise ValueError("Stage 6B selected SVM không có đủ 52 lớp/3072 feature.")
    search_metadata = read_json(STAGE6B_SEARCH_METADATA)
    selected_hash = sha256_file(STAGE6B_SELECTED_MODEL)
    if selected_hash != search_metadata.get("selected_model_sha256"):
        raise ValueError("Stage 6B selected model hash không khớp metadata.")

    return {
        "gate": stage4_model,
        "gate_variant": candidate_variant,
        "stage4_hash": stage4_hash,
        "selected": selected_model,
        "selected_hash": selected_hash,
    }


def predict_batch(
    crops: list[np.ndarray | None],
    model: Any,
    variant: dict[str, Any],
) -> list[tuple[int, float] | None]:
    features, indices = pipeline.preprocess_regions_batch(crops, variant)
    if not indices:
        return [None] * len(crops)
    predictions = pipeline.predict_feature_batch(features, model, None, None)
    result: list[tuple[int, float] | None] = [None] * len(crops)
    for index, prediction in zip(indices, predictions, strict=True):
        result[index] = prediction
    return result


def assert_pilot_baseline_consistency(
    filename: str,
    result: dict[str, Any],
    proposal_rows: list[dict[str, Any]],
    inputs: dict[str, Any],
) -> None:
    stage4 = inputs["stage4_per_image"].loc[filename]
    stage5 = inputs["stage5_per_image"].loc[filename]
    if int(result["ground_truth"]) != int(stage4.n_ground_truth):
        raise ValueError(f"{filename}: GT count lệch Stage 4.")
    if (
        int(result["proposals"]) != int(stage4.n_proposals)
        or int(result["proposals"]) != int(stage5.n_proposals)
    ):
        raise ValueError(f"{filename}: proposal count lệch Stage 4/5.")
    if (
        int(result["candidate_tp_iou50"]) != int(stage4.candidate_true_positive_iou50)
        or int(result["candidate_tp_iou50"]) != int(stage5.candidate_true_positive_iou50)
    ):
        raise ValueError(f"{filename}: candidate TP lệch Stage 4/5.")

    reference = inputs["stage6_candidates"]
    reference = reference[
        (reference.filename.astype(str) == filename)
        & reference.after_nms.astype(str).str.casefold().isin({"true", "1"})
    ]
    if len(reference) != len(proposal_rows):
        raise ValueError(f"{filename}: số Stage 6 post-NMS predictions không khớp.")
    current_boxes = sorted(
        (
            int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"]),
            int(row["predicted_class_id"]),
        )
        for row in proposal_rows
        if row["predicted_class_id"] is not None
    )
    reference_boxes = sorted(
        (
            int(row.x), int(row.y), int(row.w), int(row.h),
            int(row.predicted_class_id),
        )
        for row in reference.itertuples(index=False)
    )
    if current_boxes != reference_boxes:
        raise ValueError(f"{filename}: Stage 4 candidate predictions lệch Stage 6 artifact.")
    if int(result["foreground_predictions"]) != int(stage4.foreground_predictions):
        raise ValueError(f"{filename}: foreground count lệch Stage 4.")
    saved_detections = inputs["stage6_detections"]
    saved_detections = saved_detections[
        saved_detections.filename.astype(str) == filename
    ]
    current_detections = sorted(
        (
            int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"]),
            int(row["predicted_class_id"]),
        )
        for row in proposal_rows
        if row["predicted_class_id"] is not None
        and int(row["predicted_class_id"]) != BACKGROUND_ID
    )
    saved_detection_boxes = sorted(
        (
            int(row.x), int(row.y), int(row.w), int(row.h),
            int(row.predicted_class_id),
        )
        for row in saved_detections.itertuples(index=False)
    )
    if current_detections != saved_detection_boxes:
        raise ValueError(f"{filename}: foreground detections lệch Stage 6 artifact.")
    if int(result["detection_tp_iou50"]) != int(stage4.detection_true_positive_iou50):
        raise ValueError(f"{filename}: baseline detection TP lệch Stage 4.")


def metric_record(
    filename: str,
    scope: str,
    configuration: str,
    proposals: list[dict[str, Any]],
    gate_predictions: list[tuple[int, float] | None],
    selected_predictions: list[tuple[int, float] | None] | None,
    gt_boxes: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(proposals) != len(gate_predictions):
        raise AssertionError(f"{filename}: gate predictions/proposals length mismatch.")
    if selected_predictions is not None and len(selected_predictions) != len(proposals):
        raise AssertionError(f"{filename}: selected predictions/proposals length mismatch.")

    geometric_pairs = geometric_match(proposals, gt_boxes)
    selected_for_eval: list[tuple[int, float] | None]
    if selected_predictions is None:
        selected_for_eval = gate_predictions
    else:
        selected_for_eval = [
            None if gate is None else (
                (BACKGROUND_ID, gate[1])
                if gate[0] == BACKGROUND_ID
                else selected_predictions[index]
            )
            for index, gate in enumerate(gate_predictions)
        ]
    foreground_indices = [
        index for index, prediction in enumerate(selected_for_eval)
        if prediction is not None and prediction[0] != BACKGROUND_ID
    ]
    detection_matches: dict[int, int] = {}
    used_gt: set[int] = set()
    for candidate_index in sorted(
        foreground_indices,
        key=lambda index: selected_for_eval[index][1],
        reverse=True,
    ):
        predicted_class = selected_for_eval[candidate_index][0]
        choices = [
            (pipeline.iou_xywh(proposals[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in used_gt and int(gt["class_id"]) == predicted_class
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= IOU_THRESHOLD:
            detection_matches[candidate_index] = gt_index
            used_gt.add(gt_index)

    candidate_tp = len(geometric_pairs)
    detection_tp = len(detection_matches)
    foreground_count = len(foreground_indices)
    candidate_recall = candidate_tp / len(gt_boxes) if gt_boxes else float("nan")
    candidate_precision = candidate_tp / len(proposals) if proposals else 0.0
    detection_recall = detection_tp / len(gt_boxes) if gt_boxes else float("nan")
    detection_precision = detection_tp / foreground_count if foreground_count else 0.0
    detection_f1 = (
        2 * detection_precision * detection_recall
        / (detection_precision + detection_recall)
        if np.isfinite(detection_recall) and detection_precision + detection_recall > 0
        else 0.0
    )

    correct_geometry = 0
    wrong_geometry = 0
    background_geometry = 0
    error_rows: list[dict[str, Any]] = []
    proposal_rows: list[dict[str, Any]] = []
    for candidate_index, proposal in enumerate(proposals):
        gate = gate_predictions[candidate_index]
        selected = selected_for_eval[candidate_index]
        best_gt_iou = max(
            (pipeline.iou_xywh(proposal, gt) for gt in gt_boxes),
            default=0.0,
        )
        matched_gt_index = geometric_pairs.get(candidate_index)
        matched_gt_class = (
            int(gt_boxes[matched_gt_index]["class_id"])
            if matched_gt_index is not None else None
        )
        same_class_iou = max(
            (
                pipeline.iou_xywh(proposal, gt)
                for gt in gt_boxes
                if selected is not None and int(gt["class_id"]) == selected[0]
            ),
            default=0.0,
        )
        if matched_gt_index is not None and selected is not None:
            if selected[0] == BACKGROUND_ID:
                background_geometry += 1
                category = "matched_gt_predicted_background"
            elif selected[0] != matched_gt_class:
                wrong_geometry += 1
                category = "matched_gt_wrong_class"
            else:
                correct_geometry += 1
                category = "matched_gt_correct_class"
        elif matched_gt_index is not None:
            category = "matched_gt_no_prediction"
        elif selected is not None and selected[0] == BACKGROUND_ID:
            category = "unmatched_background_candidate"
        elif selected is not None and same_class_iou >= IOU_THRESHOLD:
            category = "duplicate_candidate_for_annotated_gt"
        elif selected is not None:
            category = "unmatched_foreground_candidate_unverified"
        else:
            category = "candidate_no_prediction"

        record = {
            "configuration": configuration,
            "scope": scope,
            "filename": filename,
            "candidate_index": candidate_index,
            "x": int(proposal["x"]),
            "y": int(proposal["y"]),
            "w": int(proposal["w"]),
            "h": int(proposal["h"]),
            "generator_score": float(proposal["score"]),
            "gate_class_id": gate[0] if gate is not None else None,
            "gate_decision_score": gate[1] if gate is not None else None,
            "predicted_class_id": selected[0] if selected is not None else None,
            "decision_score": selected[1] if selected is not None else None,
            "is_background": bool(selected is not None and selected[0] == BACKGROUND_ID),
            "best_gt_iou": best_gt_iou,
            "matched_gt_index": matched_gt_index,
            "matched_gt_class_id": matched_gt_class,
            "same_class_best_iou": same_class_iou,
            "detection_true_positive": candidate_index in detection_matches,
            "detection_matched_gt_index": detection_matches.get(candidate_index),
            "category": category,
        }
        proposal_rows.append(record)
        if category in {
            "matched_gt_predicted_background",
            "matched_gt_wrong_class",
            "matched_gt_no_prediction",
            "unmatched_foreground_candidate_unverified",
        }:
            error_rows.append({
                **record,
                "review_note": (
                    "Unmatched foreground candidate is unverified; not a confirmed false positive."
                    if category == "unmatched_foreground_candidate_unverified"
                    else "GT-matched candidate outcome; verify coordinates/class before interpretation."
                ),
            })

    row = {
        "configuration": configuration,
        "scope": scope,
        "filename": filename,
        "ground_truth": len(gt_boxes),
        "proposals": len(proposals),
        "candidate_tp_iou50": candidate_tp,
        "candidate_recall": candidate_recall,
        "candidate_precision_proxy": candidate_precision,
        "foreground_predictions": foreground_count,
        "detection_tp_iou50": detection_tp,
        "detection_precision_proxy": detection_precision,
        "detection_recall": detection_recall,
        "detection_f1": detection_f1,
        "matched_gt_correct_class": correct_geometry,
        "matched_gt_wrong_class": wrong_geometry,
        "matched_gt_background": background_geometry,
        "unmatched_foreground_candidate_unverified": sum(
            item["category"] == "unmatched_foreground_candidate_unverified"
            for item in proposal_rows
        ),
        "unmatched_background_candidate": sum(
            item["category"] == "unmatched_background_candidate"
            for item in proposal_rows
        ),
        "matched_gt_no_prediction": sum(
            item["category"] == "matched_gt_no_prediction"
            for item in proposal_rows
        ),
    }
    return row, proposal_rows, error_rows


def consistency_check(
    generated_rows: list[dict[str, Any]],
    inputs: dict[str, Any],
    old_baseline_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    new_pilot = pd.DataFrame([
        row for row in generated_rows
        if row["scope"] == "pilot_30"
        and row["configuration"] == "stage4_candidate_svm_baseline"
    ]).set_index("filename")
    stage4 = inputs["stage4_per_image"]
    stage5 = inputs["stage5_per_image"]
    stage6_predictions = inputs["stage6_candidates"]
    checks: dict[str, Any] = {}
    for filename in inputs["pilot_names"]:
        actual = new_pilot.loc[filename]
        ref4 = stage4.loc[filename]
        ref5 = stage5.loc[filename]
        if int(actual.proposals) != int(ref4.n_proposals) or int(actual.proposals) != int(ref5.n_proposals):
            raise ValueError(f"{filename}: proposal count không khớp Stage 4/5.")
        if int(actual.candidate_tp_iou50) != int(ref4.candidate_true_positive_iou50):
            raise ValueError(f"{filename}: candidate TP không khớp Stage 4.")
        if int(actual.candidate_tp_iou50) != int(ref5.candidate_true_positive_iou50):
            raise ValueError(f"{filename}: candidate TP không khớp Stage 5.")

        prediction_rows = stage6_predictions[
            stage6_predictions.filename.astype(str) == filename
        ]
        prediction_rows = prediction_rows[
            prediction_rows.after_nms.astype(str).str.casefold().isin({"true", "1"})
        ]
        if len(prediction_rows) != int(actual.proposals):
            raise ValueError(f"{filename}: số Stage 6 prediction rows lệch proposal count.")
        if int((prediction_rows.predicted_class_id.astype(int) != BACKGROUND_ID).sum()) != int(ref4.foreground_predictions):
            raise ValueError(f"{filename}: Stage4 foreground predictions không khớp saved Stage6.")
        actual_baseline = pd.DataFrame([
            row for row in old_baseline_rows if row["filename"] == filename
        ])
        if int(actual_baseline.detection_tp_iou50.sum()) != int(ref4.detection_true_positive_iou50):
            raise ValueError(f"{filename}: baseline detection TP không khớp Stage4.")
        checks[filename] = {
            "candidate_count": int(actual.proposals),
            "candidate_tp": int(actual.candidate_tp_iou50),
            "baseline_detection_tp": int(actual_baseline.detection_tp_iou50.sum()),
            "stage4_counts_match": True,
            "stage5_counts_match": True,
            "stage6_prediction_count_match": True,
        }
    return {
        "pilot_images": len(checks),
        "all_per_image_checks_passed": True,
        "images": checks,
    }


def summarize_rows(rows: list[dict[str, Any]], config_name: str) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    gt_total = int(frame.ground_truth.sum())
    candidate_tp = int(frame.candidate_tp_iou50.sum())
    proposals = int(frame.proposals.sum())
    detection_tp = int(frame.detection_tp_iou50.sum())
    foreground = int(frame.foreground_predictions.sum())
    candidate_macro_recall = float(frame.candidate_recall.mean())
    candidate_macro_precision = float(frame.candidate_precision_proxy.mean())
    detection_macro_precision = float(frame.detection_precision_proxy.mean())
    detection_macro_recall = float(frame.detection_recall.mean())
    detection_macro_f1 = float(frame.detection_f1.mean())
    detection_micro_precision = detection_tp / foreground if foreground else 0.0
    detection_micro_recall = detection_tp / gt_total if gt_total else float("nan")
    return {
        "configuration": config_name,
        "images": int(len(frame)),
        "ground_truth": gt_total,
        "proposals": proposals,
        "candidate_tp_iou50": candidate_tp,
        "candidate_macro_recall_per_image": candidate_macro_recall,
        "candidate_macro_precision_proxy_per_image": candidate_macro_precision,
        "candidate_micro_recall": candidate_tp / gt_total if gt_total else float("nan"),
        "candidate_micro_precision_proxy": candidate_tp / proposals if proposals else 0.0,
        "proposals_per_image": proposals / len(frame) if len(frame) else float("nan"),
        "foreground_predictions": foreground,
        "detection_tp_iou50": detection_tp,
        "detection_macro_precision_per_image": detection_macro_precision,
        "detection_macro_recall_per_image": detection_macro_recall,
        "detection_macro_f1_per_image": detection_macro_f1,
        "detection_micro_precision_proxy": detection_micro_precision,
        "detection_micro_recall": detection_micro_recall,
        "detection_micro_f1": (
            2 * detection_micro_precision * detection_micro_recall
            / (detection_micro_precision + detection_micro_recall)
            if detection_micro_precision + detection_micro_recall > 0 else 0.0
        ),
        "matched_gt_correct_class": int(frame.matched_gt_correct_class.sum()),
        "matched_gt_wrong_class": int(frame.matched_gt_wrong_class.sum()),
        "matched_gt_background": int(frame.matched_gt_background.sum()),
        "unmatched_foreground_candidate_unverified": int(
            frame.unmatched_foreground_candidate_unverified.sum()
        ),
        "unmatched_background_candidate": int(frame.unmatched_background_candidate.sum()),
    }


def main() -> None:
    inputs = verify_inputs()
    models = load_models()
    filenames = set(inputs["image_names"])
    annotations = load_selected_annotations(filenames)
    val_gt_count = sum(len(rows) for rows in annotations.values())
    if not val_gt_count:
        raise ValueError("Không tìm thấy validation annotations cho 456 ảnh.")
    pilot_names = set(inputs["pilot_names"])
    all_rows: list[dict[str, Any]] = []
    all_proposal_rows: list[dict[str, Any]] = []
    all_error_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    baseline_pilot_rows: list[dict[str, Any]] = []
    image_names = inputs["image_names"]

    for filename in tqdm(image_names, desc="Stage 6B baseline + validation"):
        image_path = VAL_IMAGE_DIR / filename
        started_total = time.perf_counter()
        read_started = time.perf_counter()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        read_seconds = time.perf_counter() - read_started
        if image is None or image.size == 0:
            raise OSError(f"Không đọc được validation image: {image_path}")
        gt_boxes = to_xywh(annotations[filename])

        generation_started = time.perf_counter()
        proposals = find_candidates(
            image,
            inputs["thresholds"],
            min_side=12,
            morphology_mode="open_close",
            kernel_size=3,
            morphology_iterations=1,
            min_contour_area=18.0,
            aspect_ratio_min=0.5,
            aspect_ratio_max=2.0,
            max_side_fraction=None,
            nms_iou_threshold=NMS_THRESHOLD,
        )
        generation_seconds = time.perf_counter() - generation_started
        crops = [pipeline.crop_box(image, proposal) for proposal in proposals]

        gate_started = time.perf_counter()
        gate_predictions = predict_batch(crops, models["gate"], models["gate_variant"])
        gate_seconds = time.perf_counter() - gate_started

        stage6b_started = time.perf_counter()
        valid_foreground = [
            index for index, prediction in enumerate(gate_predictions)
            if prediction is not None and prediction[0] != BACKGROUND_ID
        ]
        foreground_crops = [crops[index] for index in valid_foreground]
        stage6b_predictions_compact = predict_batch(
            foreground_crops,
            models["selected"],
            {"size": 32, "mode": "rgb", "blur": False, "clahe": False},
        )
        stage6b_predictions: list[tuple[int, float] | None] = [None] * len(proposals)
        for index, prediction in zip(valid_foreground, stage6b_predictions_compact, strict=True):
            stage6b_predictions[index] = prediction
        stage6b_seconds = time.perf_counter() - stage6b_started

        if filename in pilot_names:
            baseline_row, baseline_proposals, baseline_errors = metric_record(
                filename,
                "pilot_30",
                "stage4_candidate_svm_baseline",
                proposals,
                gate_predictions,
                None,
                gt_boxes,
            )
            assert_pilot_baseline_consistency(
                filename,
                baseline_row,
                baseline_proposals,
                inputs,
            )
            all_rows.append(baseline_row)
            baseline_pilot_rows.append(baseline_row)
            all_proposal_rows.extend(baseline_proposals)
            all_error_rows.extend(baseline_errors)

        selected_row, selected_proposals, selected_errors = metric_record(
            filename,
            "full_val_456",
            "stage4_background_gate+stage6b_classifier",
            proposals,
            gate_predictions,
            stage6b_predictions,
            gt_boxes,
        )
        all_rows.append(selected_row)
        all_proposal_rows.extend(selected_proposals)
        all_error_rows.extend(selected_errors)

        timing_rows.append({
            "scope": "full_val_456",
            "filename": filename,
            "image_read_seconds": read_seconds,
            "generator_seconds": generation_seconds,
            "stage4_gate_batch_seconds": gate_seconds,
            "stage6b_foreground_batch_seconds": stage6b_seconds,
            "total_inference_seconds": time.perf_counter() - started_total,
            "proposals": len(proposals),
            "stage6b_classified_foreground": len(valid_foreground),
        })

    consistency = consistency_check(
        all_rows,
        inputs,
        baseline_pilot_rows,
    )
    baseline_pilot_summary = summarize_rows(
        baseline_pilot_rows,
        "stage4_candidate_svm_baseline",
    )
    selected_pilot_rows = [
        {**row, "scope": "pilot_30"}
        for row in all_rows
        if row["scope"] == "full_val_456"
        and row["filename"] in pilot_names
        and row["configuration"] == "stage4_background_gate+stage6b_classifier"
    ]
    selected_pilot_summary = summarize_rows(
        selected_pilot_rows,
        "stage4_background_gate+stage6b_classifier",
    )
    selected_full_rows = [
        row for row in all_rows
        if row["scope"] == "full_val_456"
        and row["configuration"] == "stage4_background_gate+stage6b_classifier"
    ]
    if len(selected_full_rows) != VAL_COUNT:
        raise RuntimeError(f"Thiếu full validation rows: {len(selected_full_rows)} != {VAL_COUNT}")
    selected_full_summary = summarize_rows(
        selected_full_rows,
        "stage4_background_gate+stage6b_classifier",
    )

    comparison = pd.DataFrame([
        {"scope": "pilot_30", **baseline_pilot_summary},
        {"scope": "pilot_30", **selected_pilot_summary},
        {"scope": "full_val_456", **selected_full_summary},
    ])
    per_image = pd.DataFrame(all_rows)
    timing = pd.DataFrame(timing_rows)
    pd.DataFrame(all_proposal_rows).to_csv(
        OUTPUT_FILES["predictions"], index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_error_rows).to_csv(
        OUTPUT_FILES["errors"], index=False, encoding="utf-8-sig"
    )
    comparison.to_csv(OUTPUT_FILES["comparison"], index=False, encoding="utf-8-sig")
    per_image.to_csv(OUTPUT_FILES["per_image"], index=False, encoding="utf-8-sig")
    timing.to_csv(OUTPUT_FILES["timing"], index=False, encoding="utf-8-sig")

    output_metadata = {
        "stage": "stage6b",
        "phase": "E_end_to_end_detection",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": "Stage 4 candidate SVM background gate, then Stage 6B 52-class SVM on foreground crops",
        "images": {"pilot_30": PILOT_COUNT, "full_val_456": VAL_COUNT},
        "ground_truth": {
            "pilot_30": int(baseline_pilot_summary["ground_truth"]),
            "full_val_456": val_gt_count,
        },
        "iou_threshold": IOU_THRESHOLD,
        "matching": "score-ordered greedy one-to-one; geometry candidate matching uses generator score; detection matching uses classifier decision score and requires class equality",
        "candidate_generator": {
            "thresholds_file": str(HSV_FILE.relative_to(ROOT)),
            "config": {
                "morphology_mode": "open_close",
                "kernel_size": 3,
                "morphology_iterations": 1,
                "min_side": 12,
                "min_contour_area": 18.0,
                "aspect_ratio_min": 0.5,
                "aspect_ratio_max": 2.0,
                "max_side_fraction": None,
                "nms_iou_threshold": NMS_THRESHOLD,
            },
            "test_accessed": False,
        },
        "models": {
            "stage4_candidate_gate_sha256": models["stage4_hash"],
            "stage6b_classifier_sha256": models["selected_hash"],
        },
        "consistency_check": consistency,
        "validation_used_for_fit": False,
        "test_accessed": False,
        "unmatched_foreground_semantics": "annotation-unmatched candidates are unverified, not confirmed false positives",
        "metric_semantics": {
            "macro": "mean of per-image metrics (Stage 4 evaluator); recall excludes images with no GT using NaN-aware mean",
            "micro": "global TP/GT or TP/proposal/prediction totals",
            "precision": "annotation-based proxy because unmatched candidates may reflect incomplete annotations",
        },
    }
    OUTPUT_FILES["metadata"].write_text(
        json.dumps(output_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    stage4_values = inputs["stage4_summary"]["candidate_metrics"]
    lines = [
        "# Stage 6B — Giai đoạn E: End-to-end detection",
        "",
        "- Dùng Candidate Generator baseline cố định và evaluator Stage 4; IoU=0,5, greedy one-to-one.",
        "- Protocol background đã xác nhận: Stage 4 candidate SVM giữ vai trò background gate; Stage 6B SVM chỉ phân loại lại candidate mà gate đánh foreground.",
        "- Không train/retrain, không tune generator, không dùng Stage 5 experimental, không truy cập test.",
        "- Precision theo annotation là proxy; unmatched foreground candidate chưa được xem là false positive đã xác minh.",
        "",
        "## Kết quả",
        "",
        "| Phạm vi/cấu hình | Ảnh | GT | Candidate TP | Candidate macro recall | Candidate micro recall | Proposal/ảnh | Detection TP | Detection macro P/R/F1 | Detection micro P/R/F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in comparison.to_dict(orient="records"):
        lines.append(
            f"| {row['scope']} / {row['configuration']} | {row['images']} | "
            f"{row['ground_truth']} | {row['candidate_tp_iou50']} | "
            f"{row['candidate_macro_recall_per_image']:.4f} | "
            f"{row['candidate_micro_recall']:.4f} | {row['proposals_per_image']:.2f} | "
            f"{row['detection_tp_iou50']} | "
            f"{row['detection_macro_precision_per_image']:.4f}/"
            f"{row['detection_macro_recall_per_image']:.4f}/"
            f"{row['detection_macro_f1_per_image']:.4f} | "
            f"{row['detection_micro_precision_proxy']:.4f}/"
            f"{row['detection_micro_recall']:.4f}/"
            f"{row['detection_micro_f1']:.4f} |"
        )
    lines.extend([
        "",
        "## Pilot consistency",
        "",
        f"- Candidate Generator mới trên cùng 30 ảnh: proposal count và candidate TP khớp từng ảnh với Stage 4 và Stage 5 baseline: **{consistency['all_per_image_checks_passed']}**.",
        "- Baseline candidate SVM count foreground và detection TP khớp với kết quả Stage 4/6 đã lưu; SVM model Stage 4 có hash giữ nguyên.",
        f"- Tham chiếu metric Stage 4 pilot: candidate macro recall {stage4_values['candidate_recall_macro_image']:.4f}, detection macro precision/recall/F1 {stage4_values['detection_precision_macro_image']:.4f}/{stage4_values['detection_recall_macro_image']:.4f}/{stage4_values['detection_f1_macro_image']:.4f}.",
        "- Pilot 30 ảnh và full validation 456 ảnh là hai phạm vi khác nhau; không diễn giải chênh metric giữa hai phạm vi như thay đổi mô hình.",
        "",
        "## Background và giới hạn",
        "",
        "- SVM Stage 6B chỉ có 52 lớp biển. Không gán thêm background label; background gating được giữ nguyên từ candidate SVM Stage 4.",
        "- Unmatched foreground count là danh sách cần rà soát, không phải false-positive ground truth.",
        "- Stage 6B classifier thay nhãn lớp sau gate; kết quả không tương đương với huấn luyện candidate/background SVM mới.",
        "",
        "## Artifact",
        "",
        "- `detection_comparison.csv`, `detection_per_image.csv`, `timing_comparison.csv`.",
        "- `detection_candidate_predictions.csv`, `detection_error_analysis.csv`.",
        "- `detection_evaluation_metadata.json`.",
        "",
    ])
    OUTPUT_FILES["report"].write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_files": {key: str(path) for key, path in OUTPUT_FILES.items()},
        "consistency_passed": consistency["all_per_image_checks_passed"],
        "summaries": comparison.to_dict(orient="records"),
        "candidate_prediction_rows": len(all_proposal_rows),
        "error_rows": len(all_error_rows),
        "test_accessed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

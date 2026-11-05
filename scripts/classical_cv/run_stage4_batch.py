"""Đối chiếu inference tuần tự/batch và chạy lại pilot Stage 4 trên ảnh đã lưu."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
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
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts" / "classical_cv"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_image_processing as pipeline
from image_processing import (
    find_candidates,
    generate_candidate_proposals,
    non_maximum_suppression,
)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

REPORT_DIR = ROOT / "reports" / "stage4"
PILOT_DIR = ROOT / "reports" / "classical_cv" / "flatten_v2" / "pilot"
DATA_DIR = ROOT / "data" / "processed" / "flatten_v2" / "pilot"
INTERIM_DIR = ROOT / "data" / "interim" / "classical_cv" / "flatten_v2" / "pilot"
MODEL_DIR = ROOT / "models" / "classical_cv" / "flatten_v2" / "pilot"
SOURCE_IMAGES = ROOT / "data" / "processed" / "detection" / "images"
ANNOTATIONS = ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv"
CLASS_MAPPING = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
REPEATS = 2
SCORE_ATOL = 1e-10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: profiling batch inference và pilot.")
    parser.add_argument("--task", choices=("profile", "pilot"), default="profile")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"JSON phải chứa object: {path}")
    return value


def ensure_inputs() -> None:
    required = (
        PILOT_DIR / "run_summary.json",
        INTERIM_DIR / "candidate_evaluation.csv",
        DATA_DIR / "selected_source_images.csv",
        DATA_DIR / "X_val.npy",
        DATA_DIR / "y_val.npy",
        MODEL_DIR / "svm.joblib",
        MODEL_DIR / "candidate_svm.joblib",
        MODEL_DIR / "selected_config.json",
        MODEL_DIR / "candidate_config.json",
        ROOT / "models" / "classical_cv" / "pilot" / "hsv_thresholds.yaml",
        ANNOTATIONS,
        CLASS_MAPPING,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu đầu vào Stage 4:\n" + "\n".join(missing))


def load_models() -> dict[str, Any]:
    selected_config = load_json(MODEL_DIR / "selected_config.json")
    candidate_config = load_json(MODEL_DIR / "candidate_config.json")
    if (
        selected_config.get("name") != "rgb_32"
        or selected_config.get("kernel") != "rbf"
        or selected_config.get("pca")
        or candidate_config.get("preprocessing", {}).get("name") != "rgb_32"
        or candidate_config.get("preprocessing", {}).get("kernel") != "rbf"
    ):
        raise ValueError("Model/config pilot không đúng RGB 32×32, RBF, không PCA.")
    mapping = pd.read_csv(
        CLASS_MAPPING, encoding="utf-8-sig",
        usecols=["class_id", "name_vi", "name_en"],
    )
    mapping["class_id"] = mapping["class_id"].astype(int)
    if set(mapping["class_id"]) != set(range(52)):
        raise ValueError("Class mapping phải có ID 0..51; background được đọc từ config.")
    background_id = int(candidate_config["background_class_id"])
    if background_id != 52 or background_id in set(mapping["class_id"]):
        raise ValueError("Background class ID không khớp mapping đã xác minh.")

    thresholds, source = pipeline.load_hsv_thresholds()
    candidate_model = joblib.load(MODEL_DIR / "candidate_svm.joblib")
    candidate_scaler_path = MODEL_DIR / "candidate_scaler.joblib"
    candidate_pca_path = MODEL_DIR / "candidate_pca.joblib"
    return {
        "classification_model": joblib.load(MODEL_DIR / "svm.joblib"),
        "candidate_model": candidate_model,
        "candidate_scaler": joblib.load(candidate_scaler_path) if candidate_scaler_path.is_file() else None,
        "candidate_pca": joblib.load(candidate_pca_path) if candidate_pca_path.is_file() else None,
        "candidate_variant": candidate_config["preprocessing"],
        "classification_variant": selected_config,
        "thresholds": thresholds,
        "threshold_source": source,
        "background_id": background_id,
        "mapping": mapping,
    }


def load_saved_pilot_images() -> dict[str, list[str]]:
    run = load_json(PILOT_DIR / "run_summary.json")
    if run.get("images_processed") != {"train": 100, "val": 30} or run.get("test_accessed"):
        raise ValueError("Pilot cũ không đúng 100/30 hoặc đã truy cập test.")
    selected = pd.read_csv(DATA_DIR / "selected_source_images.csv", encoding="utf-8-sig")
    result = {
        split: selected.loc[selected["split"] == split, "filename"].astype(str).tolist()
        for split in ("train", "val")
    }
    if len(result["train"]) != 100 or len(result["val"]) != 30:
        raise ValueError("Danh sách ảnh pilot đã lưu không đúng 100 train/30 validation.")
    if len(set(result["train"])) != 100 or len(set(result["val"])) != 30:
        raise ValueError("Danh sách pilot có filename lặp.")
    return result


def load_selected_annotations(images: dict[str, list[str]]) -> pd.DataFrame:
    selected = {filename: split for split, names in images.items() for filename in names}
    rows = []
    required = {"filename", "class_id", "xmin", "ymin", "xmax", "ymax"}
    with ANNOTATIONS.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("annotations_fixed.csv thiếu trường bbox.")
        for row in reader:
            split = selected.get(row["filename"])
            if split is None:
                continue
            rows.append({
                "filename": row["filename"],
                "split": split,
                "class_id": int(row["class_id"]),
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
            })
    return pd.DataFrame(rows)


def read_image(split: str, filename: str) -> np.ndarray:
    image = cv2.imread(str(SOURCE_IMAGES / split / filename), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise OSError(f"Không đọc được ảnh {split}/{filename}.")
    return image


def extract_crops(
    image: np.ndarray,
    proposals: list[dict[str, Any]],
) -> tuple[list[np.ndarray | None], float]:
    started = time.perf_counter()
    crops = [pipeline.crop_box(image, proposal) for proposal in proposals]
    return crops, time.perf_counter() - started


def sequential_predict(
    crops: list[np.ndarray | None],
    models: dict[str, Any],
) -> tuple[list[tuple[int, float] | None], dict[str, float]]:
    result: list[tuple[int, float] | None] = [None] * len(crops)
    times = {"preprocessing": 0.0, "scaler_pca": 0.0, "svm_prediction": 0.0}
    variant = models["candidate_variant"]
    for index, crop in enumerate(crops):
        if crop is None or crop.size == 0:
            continue
        started = time.perf_counter()
        try:
            feature = pipeline.preprocess_for_svm(
                crop, size=int(variant["size"]), mode=str(variant["mode"]),
                blur=bool(variant.get("blur")), clahe=bool(variant.get("clahe")),
            ).reshape(1, -1)
        except (ValueError, cv2.error):
            continue
        times["preprocessing"] += time.perf_counter() - started
        started = time.perf_counter()
        transformed = pipeline.transform_feature_batch(
            feature, models["candidate_scaler"], models["candidate_pca"]
        )
        times["scaler_pca"] += time.perf_counter() - started
        started = time.perf_counter()
        scores = models["candidate_model"].decision_function(transformed)
        decoded = pipeline.decode_decision_scores(
            np.asarray(scores), models["candidate_model"].classes_
        )
        times["svm_prediction"] += time.perf_counter() - started
        result[index] = decoded[0]
    return result, times


def batch_predict(
    crops: list[np.ndarray | None],
    models: dict[str, Any],
) -> tuple[list[tuple[int, float] | None], dict[str, float]]:
    started = time.perf_counter()
    features, valid_indices = pipeline.preprocess_regions_batch(
        crops, models["candidate_variant"]
    )
    preprocess_seconds = time.perf_counter() - started
    result: list[tuple[int, float] | None] = [None] * len(crops)
    if not valid_indices:
        return result, {
            "preprocessing": preprocess_seconds,
            "scaler_pca": 0.0,
            "svm_prediction": 0.0,
        }
    started = time.perf_counter()
    transformed = pipeline.transform_feature_batch(
        features, models["candidate_scaler"], models["candidate_pca"]
    )
    transform_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = models["candidate_model"].decision_function(transformed)
    decoded = pipeline.decode_decision_scores(
        np.asarray(scores), models["candidate_model"].classes_
    )
    predict_seconds = time.perf_counter() - started
    for index, prediction in zip(valid_indices, decoded):
        result[index] = prediction
    return result, {
        "preprocessing": preprocess_seconds,
        "scaler_pca": transform_seconds,
        "svm_prediction": predict_seconds,
    }


def geometric_matches(
    proposals: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
) -> tuple[dict[int, int], set[int]]:
    assigned: dict[int, int] = {}
    matched_gt: set[int] = set()
    for index in sorted(range(len(proposals)), key=lambda idx: proposals[idx]["score"], reverse=True):
        choices = [
            (pipeline.iou_xywh(proposals[index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in matched_gt
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= 0.5:
            assigned[index] = gt_index
            matched_gt.add(gt_index)
    return assigned, matched_gt


def evaluate_predictions(
    filename: str,
    proposals: list[dict[str, Any]],
    predictions: list[tuple[int, float] | None],
    gt_rows: pd.DataFrame,
    background_id: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    gt_boxes = [pipeline.xyxy_to_xywh(row) for _, row in gt_rows.iterrows()]
    geometric_pairs, candidate_matched_gt = geometric_matches(proposals, gt_boxes)
    candidate_tp = len(geometric_pairs)
    candidate_recall = candidate_tp / len(gt_boxes) if gt_boxes else float("nan")
    candidate_precision = candidate_tp / len(proposals) if proposals else 0.0
    foreground = [
        index for index, prediction in enumerate(predictions)
        if prediction is not None and prediction[0] != background_id
    ]
    detected_gt: set[int] = set()
    detection_tp = 0
    for index in sorted(foreground, key=lambda idx: predictions[idx][1], reverse=True):
        predicted_class = predictions[index][0]
        choices = [
            (pipeline.iou_xywh(proposals[index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in detected_gt and int(gt["class_id"]) == predicted_class
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= 0.5:
            detection_tp += 1
            detected_gt.add(gt_index)

    detection_precision = detection_tp / len(foreground) if foreground else 0.0
    detection_recall = detection_tp / len(gt_boxes) if gt_boxes else float("nan")
    detection_f1 = (
        2 * detection_precision * detection_recall / (detection_precision + detection_recall)
        if np.isfinite(detection_recall) and detection_precision + detection_recall > 0 else 0.0
    )
    result = {
        "filename": filename,
        "n_ground_truth": len(gt_boxes),
        "n_proposals": len(proposals),
        "candidate_true_positive_iou50": candidate_tp,
        "candidate_recall_iou50": candidate_recall,
        "candidate_precision_iou50": candidate_precision,
        "foreground_predictions": len(foreground),
        "detection_true_positive_iou50": detection_tp,
        "detection_precision": detection_precision,
        "detection_recall": detection_recall,
        "detection_f1": detection_f1,
    }
    errors: list[dict[str, Any]] = []
    for candidate_index, gt_index in geometric_pairs.items():
        prediction = predictions[candidate_index]
        if prediction is None:
            continue
        gt_class = int(gt_boxes[gt_index]["class_id"])
        if prediction[0] == background_id:
            case_type = "matched_candidate_predicted_background"
        elif prediction[0] != gt_class:
            case_type = "matched_candidate_wrong_class"
        else:
            continue
        errors.append({
            "case_type": case_type, "filename": filename,
            "candidate_index": candidate_index, "gt_index": gt_index,
            "gt_class_id": gt_class, "predicted_class_id": prediction[0],
            "decision_score": prediction[1],
            "iou": pipeline.iou_xywh(proposals[candidate_index], gt_boxes[gt_index]),
            "proposal": json.dumps(proposals[candidate_index]),
            "review_note": "Matched by geometry; classification error.",
        })

    for gt_index, gt in enumerate(gt_boxes):
        if gt_index not in candidate_matched_gt:
            errors.append({
                "case_type": "ground_truth_without_candidate",
                "filename": filename, "candidate_index": "",
                "gt_index": gt_index, "gt_class_id": int(gt["class_id"]),
                "predicted_class_id": "", "decision_score": "",
                "iou": 0.0, "proposal": "",
                "review_note": "Không có proposal đạt IoU >= 0.5.",
            })

    for candidate_index in foreground:
        prediction = predictions[candidate_index]
        same_class_ious = [
            pipeline.iou_xywh(proposals[candidate_index], gt)
            for gt in gt_boxes if int(gt["class_id"]) == prediction[0]
        ]
        best_iou = max(same_class_ious, default=0.0)
        if best_iou < 0.5:
            errors.append({
                "case_type": "foreground_candidate_unmatched_annotation_unverified",
                "filename": filename, "candidate_index": candidate_index,
                "gt_index": "", "gt_class_id": "",
                "predicted_class_id": prediction[0],
                "decision_score": prediction[1], "iou": best_iou,
                "proposal": json.dumps(proposals[candidate_index]),
                "review_note": "Không khớp annotation cùng lớp; cần rà soát, chưa kết luận false positive.",
            })
    return result, errors, gt_boxes


def compare_outputs(
    candidates: list[dict[str, Any]],
    sequential: list[tuple[int, float] | None],
    batch: list[tuple[int, float] | None],
    image: str,
) -> dict[str, Any]:
    if len(candidates) != len(sequential) or len(candidates) != len(batch):
        raise AssertionError(f"{image}: số output không khớp candidate.")
    mismatches = []
    score_differences = []
    for index, (left, right) in enumerate(zip(sequential, batch)):
        if (left is None) != (right is None):
            mismatches.append(index)
            continue
        if left is None:
            continue
        if left[0] != right[0]:
            mismatches.append(index)
        score_differences.append(abs(float(left[1]) - float(right[1])))
    maximum_difference = max(score_differences, default=0.0)
    if mismatches or maximum_difference > SCORE_ATOL:
        raise AssertionError(
            f"{image}: batch không tương đương; label mismatches={len(mismatches)}, "
            f"max score diff={maximum_difference:.3g}"
        )
    return {
        "filename": image,
        "candidate_count": len(candidates),
        "sequential_output_count": sum(value is not None for value in sequential),
        "batch_output_count": sum(value is not None for value in batch),
        "label_mismatches": len(mismatches),
        "max_absolute_score_difference": maximum_difference,
        "output_order_preserved": True,
        "equivalent": True,
    }


def timed_profile(images: dict[str, list[str]], models: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    annotations = load_selected_annotations({"val": images["val"], "train": []})
    timing_rows = []
    consistency_rows = []
    old_counts = pd.read_csv(INTERIM_DIR / "candidate_evaluation.csv", encoding="utf-8-sig")
    old_counts = old_counts[old_counts["filename"] != "__MEAN__"].set_index("filename")["n_proposals"]
    for filename in images["val"]:
        per_image: dict[str, list[float]] = defaultdict(list)
        read_start = time.perf_counter()
        image = read_image("val", filename)
        read_seconds = time.perf_counter() - read_start

        generation_start = time.perf_counter()
        raw_candidates = generate_candidate_proposals(image, models["thresholds"])
        generation_seconds = time.perf_counter() - generation_start
        nms_start = time.perf_counter()
        proposals = non_maximum_suppression(raw_candidates)
        nms_seconds = time.perf_counter() - nms_start
        if proposals != find_candidates(image, models["thresholds"]):
            raise AssertionError(f"{filename}: tách NMS làm thay đổi candidate output.")
        if int(old_counts.loc[filename]) != len(proposals):
            raise AssertionError(f"{filename}: số candidate khác pilot cũ.")
        crops, crop_seconds = extract_crops(image, proposals)

        sequential_results = None
        batch_results = None
        sequential_stages: dict[str, float] = {}
        batch_stages: dict[str, float] = {}
        for repeat in range(REPEATS):
            if repeat % 2 == 0:
                start = time.perf_counter()
                sequential_results, seq_stages = sequential_predict(crops, models)
                per_image["sequential_processing"].append(time.perf_counter() - start)
                for key, value in seq_stages.items():
                    per_image[f"sequential_{key}"].append(value)
                start = time.perf_counter()
                batch_results, batch_stage = batch_predict(crops, models)
                per_image["batch_processing"].append(time.perf_counter() - start)
                for key, value in batch_stage.items():
                    per_image[f"batch_{key}"].append(value)
            else:
                start = time.perf_counter()
                batch_results, batch_stage = batch_predict(crops, models)
                per_image["batch_processing"].append(time.perf_counter() - start)
                for key, value in batch_stage.items():
                    per_image[f"batch_{key}"].append(value)
                start = time.perf_counter()
                sequential_results, seq_stages = sequential_predict(crops, models)
                per_image["sequential_processing"].append(time.perf_counter() - start)
                for key, value in seq_stages.items():
                    per_image[f"sequential_{key}"].append(value)
            sequential_stages = seq_stages
            batch_stages = batch_stage

        assert sequential_results is not None and batch_results is not None
        consistency_rows.append(compare_outputs(
            proposals, sequential_results, batch_results, filename
        ))
        gt_rows = annotations[annotations["filename"] == filename]
        post_start = time.perf_counter()
        evaluate_predictions(filename, proposals, sequential_results, gt_rows, models["background_id"])
        sequential_post = time.perf_counter() - post_start
        post_start = time.perf_counter()
        evaluate_predictions(filename, proposals, batch_results, gt_rows, models["background_id"])
        batch_post = time.perf_counter() - post_start

        seq_processing = float(np.mean(per_image["sequential_processing"]))
        batch_processing = float(np.mean(per_image["batch_processing"]))
        common = read_seconds + generation_seconds + nms_seconds + crop_seconds
        seq_total = common + seq_processing + sequential_post
        batch_total = common + batch_processing + batch_post
        timing_rows.append({
            "filename": filename,
            "candidate_count": len(proposals),
            "read_image_seconds": read_seconds,
            "candidate_generation_seconds": generation_seconds,
            "nms_seconds": nms_seconds,
            "crop_extraction_seconds": crop_seconds,
            "sequential_preprocessing_seconds": float(np.mean(per_image["sequential_preprocessing"])),
            "sequential_scaler_pca_seconds": float(np.mean(per_image["sequential_scaler_pca"])),
            "sequential_svm_prediction_seconds": float(np.mean(per_image["sequential_svm_prediction"])),
            "sequential_postprocessing_seconds": sequential_post,
            "sequential_total_seconds": seq_total,
            "batch_preprocessing_seconds": float(np.mean(per_image["batch_preprocessing"])),
            "batch_scaler_pca_seconds": float(np.mean(per_image["batch_scaler_pca"])),
            "batch_svm_prediction_seconds": float(np.mean(per_image["batch_svm_prediction"])),
            "batch_postprocessing_seconds": batch_post,
            "batch_total_seconds": batch_total,
        })

    timing = pd.DataFrame(timing_rows)
    return timing, pd.DataFrame(consistency_rows)


def summarize_timing(timing: pd.DataFrame) -> pd.DataFrame:
    stages = [
        ("Đọc ảnh", "read_image_seconds", "read_image_seconds"),
        ("Tạo candidate", "candidate_generation_seconds", "candidate_generation_seconds"),
        ("NMS", "nms_seconds", "nms_seconds"),
        ("Crop extraction", "crop_extraction_seconds", "crop_extraction_seconds"),
        ("Preprocessing", "sequential_preprocessing_seconds", "batch_preprocessing_seconds"),
        ("Scaler/PCA", "sequential_scaler_pca_seconds", "batch_scaler_pca_seconds"),
        ("SVM prediction", "sequential_svm_prediction_seconds", "batch_svm_prediction_seconds"),
        ("Post-processing", "sequential_postprocessing_seconds", "batch_postprocessing_seconds"),
        ("Total inference", "sequential_total_seconds", "batch_total_seconds"),
    ]
    rows = []
    for label, sequential_col, batch_col in stages:
        seq_values, batch_values = timing[sequential_col], timing[batch_col]
        seq_total, batch_total = float(seq_values.sum()), float(batch_values.sum())
        rows.append({
            "stage": label,
            "sequential_average_seconds": float(seq_values.mean()),
            "sequential_median_seconds": float(seq_values.median()),
            "sequential_total_seconds": seq_total,
            "batch_average_seconds": float(batch_values.mean()),
            "batch_median_seconds": float(batch_values.median()),
            "batch_total_seconds": batch_total,
            "speedup": seq_total / batch_total if batch_total else float("inf"),
        })
    return pd.DataFrame(rows)


def plot_timing(summary: pd.DataFrame, output: Path) -> None:
    frame = summary[summary["stage"] != "Total inference"]
    figure, axis = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(frame))
    axis.barh(positions - 0.18, frame["sequential_average_seconds"], height=0.35, label="Tuần tự")
    axis.barh(positions + 0.18, frame["batch_average_seconds"], height=0.35, label="Batch")
    axis.set_yticks(positions)
    axis.set_yticklabels(frame["stage"])
    axis.set_xlabel("Thời gian trung bình mỗi ảnh (giây)")
    axis.set_title("Profiling inference trên 30 ảnh validation pilot")
    axis.legend()
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def run_profile(images: dict[str, list[str]], models: dict[str, Any]) -> dict[str, Any]:
    output = REPORT_DIR / "profile"
    if output.exists():
        raise FileExistsError(f"Không ghi đè profile Stage 4 đã có: {output}")
    output.mkdir(parents=True)
    timing, consistency = timed_profile(images, models)
    summary = summarize_timing(timing)
    if not consistency["equivalent"].all():
        raise AssertionError("Có prediction khác nhau giữa tuần tự và batch.")
    timing.to_csv(output / "timing_per_image.csv", index=False, encoding="utf-8-sig")
    consistency.to_csv(output / "inference_consistency.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORT_DIR / "timing_comparison.csv", index=False, encoding="utf-8-sig")
    plot_timing(summary, REPORT_DIR / "timing_comparison.png")
    overall = summary[summary["stage"] == "Total inference"].iloc[0].to_dict()
    profile_result = {
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "images": len(images["val"]),
        "seed": 42,
        "repeats_per_method": REPEATS,
        "total_inference": overall,
        "prediction_mismatches": int(consistency["label_mismatches"].sum()),
        "max_absolute_score_difference": float(consistency["max_absolute_score_difference"].max()),
        "candidate_count_matches_old_pilot": True,
        "test_accessed": False,
    }
    (output / "profile_summary.json").write_text(
        json.dumps(profile_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return profile_result


def classification_metrics(models: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float]]:
    features = np.load(DATA_DIR / "X_val.npy")
    labels = np.load(DATA_DIR / "y_val.npy")
    model = models["classification_model"]
    # Crop-level sequential/batch parity; same saved model and original features.
    sequential = np.asarray([
        model.predict(features[index:index + 1])[0]
        for index in range(len(features))
    ])
    batch = np.asarray(model.predict(features))
    if not np.array_equal(sequential, batch):
        raise AssertionError("Crop-level prediction khác nhau giữa predict tuần tự và batch.")
    ids = np.unique(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, batch, labels=ids, average=None, zero_division=0
    )
    mapping = models["mapping"].set_index("class_id")
    rows = [
        {
            "class_id": int(class_id),
            "class_name": mapping.loc[class_id, "name_vi"],
            "precision": float(p),
            "recall": float(r),
            "f1_score": float(score),
            "support": int(n),
        }
        for class_id, p, r, score, n in zip(ids, precision, recall, f1, support)
    ]
    report = classification_report(
        labels, batch, labels=ids, output_dict=True, zero_division=0
    )
    rows.extend([
        {
            "class_id": "macro_avg", "class_name": "Macro average",
            "precision": report["macro avg"]["precision"],
            "recall": report["macro avg"]["recall"],
            "f1_score": report["macro avg"]["f1-score"],
            "support": int(report["macro avg"]["support"]),
        },
        {
            "class_id": "weighted_avg", "class_name": "Weighted average",
            "precision": report["weighted avg"]["precision"],
            "recall": report["weighted avg"]["recall"],
            "f1_score": report["weighted avg"]["f1-score"],
            "support": int(report["weighted avg"]["support"]),
        },
    ])
    aggregates = {
        "accuracy": float(accuracy_score(labels, batch)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(f1_score(labels, batch, labels=ids, average="macro", zero_division=0)),
        "macro_f1_all_labels": float(f1_score(labels, batch, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, batch, average="weighted", zero_division=0)),
        "classes_evaluated": int(len(ids)),
        "samples": int(len(labels)),
    }
    return pd.DataFrame(rows), labels, batch, aggregates


def draw_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    models: dict[str, Any],
    output: Path,
) -> None:
    class_ids = np.unique(labels)
    predicted_only = np.setdiff1d(np.unique(predictions), class_ids)
    columns = np.append(class_ids, -1) if len(predicted_only) else class_ids
    row_index = {int(class_id): index for index, class_id in enumerate(class_ids)}
    column_index = {int(class_id): index for index, class_id in enumerate(class_ids)}
    if len(predicted_only):
        column_index.update({int(class_id): len(class_ids) for class_id in predicted_only})
    matrix = np.zeros((len(class_ids), len(columns)), dtype=np.int64)
    for truth, prediction in zip(labels, predictions):
        matrix[row_index[int(truth)], column_index[int(prediction)]] += 1
    figure_size = max(10, len(class_ids) * 0.24)
    figure, axis = plt.subplots(figsize=(figure_size + 1, figure_size))
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    names = models["mapping"].set_index("class_id")["name_vi"]
    axis.set_xticks(range(len(columns)))
    axis.set_yticks(range(len(class_ids)))
    column_names = [
        f"{cid}: {names.loc[cid]}" if cid != -1 else "Lớp dự đoán không có GT"
        for cid in columns
    ]
    axis.set_xticklabels(column_names, rotation=90, fontsize=6)
    axis.set_yticklabels([f"{cid}: {names.loc[cid]}" for cid in class_ids], fontsize=6)
    axis.set_xlabel("Nhãn dự đoán")
    axis.set_ylabel("Nhãn thực tế")
    axis.set_title(f"Confusion matrix validation ({len(class_ids)} lớp có ground truth)")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def run_detection_pilot(
    images: dict[str, list[str]],
    models: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    annotations = load_selected_annotations({"val": images["val"], "train": []})
    old_evaluation = pd.read_csv(INTERIM_DIR / "candidate_evaluation.csv", encoding="utf-8-sig")
    old_counts = old_evaluation[old_evaluation["filename"] != "__MEAN__"].set_index("filename")["n_proposals"]
    per_image = []
    error_rows = []
    visual_paths: dict[str, np.ndarray] = {}
    for filename in images["val"]:
        image = read_image("val", filename)
        proposals = find_candidates(image, models["thresholds"])
        if len(proposals) != int(old_counts.loc[filename]):
            raise AssertionError(f"{filename}: candidate count differs from old pilot.")
        crops, _ = extract_crops(image, proposals)
        predictions = pipeline.classify_regions_batch(
            crops, models["candidate_model"], models["candidate_scaler"],
            models["candidate_pca"], models["candidate_variant"],
        )
        gt_rows = annotations[annotations["filename"] == filename]
        result, errors, gt_boxes = evaluate_predictions(
            filename, proposals, predictions, gt_rows, models["background_id"]
        )
        per_image.append(result)
        error_rows.extend(errors)
        if errors:
            canvas = image.copy()
            for gt in gt_boxes:
                pipeline.draw_box(canvas, gt, (0, 255, 0), f"GT {int(gt['class_id'])}")
            relevant = sorted(errors, key=lambda item: (
                item["case_type"], int(item["candidate_index"]) if item["candidate_index"] != "" else -1
            ))
            for error in relevant:
                if error["candidate_index"] == "":
                    continue
                index = int(error["candidate_index"])
                prediction = predictions[index]
                label = f"{error['case_type']} p={prediction[0] if prediction else 'invalid'}"
                pipeline.draw_box(canvas, proposals[index], (0, 0, 255), label[:48])
            visual_paths[filename] = canvas
    result_frame = pd.DataFrame(per_image)
    error_frame = pd.DataFrame(error_rows)
    return result_frame, error_frame, pd.DataFrame([
        {"filename": filename, "image": image}
        for filename, image in visual_paths.items()
    ])


def save_error_analysis(error_frame: pd.DataFrame, visual_data: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True)
    if error_frame.empty:
        error_frame = pd.DataFrame(columns=[
            "case_type", "filename", "candidate_index", "gt_index", "gt_class_id",
            "predicted_class_id", "decision_score", "iou", "proposal", "review_note",
        ])
    error_frame.to_csv(output / "error_cases.csv", index=False, encoding="utf-8-sig")
    for case_type, group in error_frame.groupby("case_type", dropna=False):
        group.to_csv(output / f"{case_type}.csv", index=False, encoding="utf-8-sig")
    images_dir = output / "images"
    images_dir.mkdir()
    images_by_name = {
        row.filename: row.image for row in visual_data.itertuples(index=False)
    } if not visual_data.empty else {}
    selected = error_frame.drop_duplicates(["case_type", "filename"]).groupby(
        "case_type", sort=True
    ).head(8)
    for index, row in enumerate(selected.itertuples(index=False)):
        image = images_by_name.get(row.filename)
        if image is not None:
            destination = images_dir / f"{index:02d}_{row.case_type}_{Path(row.filename).stem}.jpg"
            if not cv2.imwrite(str(destination), image):
                raise OSError(f"Không ghi được ảnh rà soát: {destination}")


def run_pilot(
    images: dict[str, list[str]],
    models: dict[str, Any],
    profile_result: dict[str, Any],
) -> dict[str, Any]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    output = REPORT_DIR / "pilot_batch"
    if output.exists():
        raise FileExistsError(f"Không ghi đè kết quả pilot Stage 4 đã có: {output}")
    if profile_result.get("prediction_mismatches") != 0:
        raise RuntimeError("Không chạy lại pilot vì profile chưa chứng minh tương đương.")
    output.mkdir(parents=True)

    report_frame, y_true, y_pred, classification = classification_metrics(models)
    report_frame.to_csv(REPORT_DIR / "classification_report.csv", index=False, encoding="utf-8-sig")
    draw_confusion_matrix(
        y_true, y_pred, models, REPORT_DIR / "confusion_matrix.png"
    )
    detection_frame, errors, visual_data = run_detection_pilot(images, models)
    if len(detection_frame) != 30:
        raise AssertionError("Pilot validation cần đủ đúng 30 ảnh.")
    detection_frame.to_csv(output / "detection_per_image.csv", index=False, encoding="utf-8-sig")
    save_error_analysis(errors, visual_data, REPORT_DIR / "error_analysis")

    baseline = pd.read_csv(INTERIM_DIR / "candidate_evaluation.csv", encoding="utf-8-sig")
    baseline = baseline[baseline["filename"] != "__MEAN__"].copy()
    baseline["detection_f1"] = np.where(
        baseline["classified_detection_recall_iou50"] + baseline["classified_detection_precision_iou50"] > 0,
        2 * baseline["classified_detection_recall_iou50"] * baseline["classified_detection_precision_iou50"]
        / (baseline["classified_detection_recall_iou50"] + baseline["classified_detection_precision_iou50"]),
        0.0,
    )
    metric_pairs = [
        ("candidate_recall_iou50", "candidate_recall_iou50", "Candidate recall@IoU 0.5"),
        ("candidate_precision_iou50", "candidate_precision_iou50", "Candidate precision@IoU 0.5"),
        ("classified_detection_precision_iou50", "detection_precision", "End-to-end detection precision"),
        ("classified_detection_recall_iou50", "detection_recall", "End-to-end detection recall"),
        ("detection_f1", "detection_f1", "End-to-end detection F1"),
        ("n_proposals", "n_proposals", "Average proposals/image"),
        ("processing_seconds", None, "Inference time/image"),
    ]
    timing = pd.read_csv(REPORT_DIR / "timing_comparison.csv", encoding="utf-8-sig")
    timing_total = timing[timing["stage"] == "Total inference"].iloc[0]
    rows = []
    for old_col, new_col, label in metric_pairs:
        old_value = float(baseline[old_col].mean())
        if new_col is None:
            sequential_value = float(timing_total["sequential_average_seconds"])
            batch_value = float(timing_total["batch_average_seconds"])
        else:
            sequential_col = new_col
            batch_col = new_col
            sequential_value = float(detection_frame[sequential_col].mean())
            batch_value = sequential_value
        rows.append({
            "metric": label,
            "original_pilot_sequential": old_value,
            "reproduced_sequential": sequential_value,
            "batch_pilot": batch_value,
        })
    old_classification = pd.read_csv(
        INTERIM_DIR / "preprocessing_comparison.csv", encoding="utf-8-sig"
    )
    old_selected = old_classification.loc[
        (old_classification["variant"] == "rgb_32")
        & (old_classification["kernel"] == "rbf")
        & (~old_classification["scaler"].astype(bool))
        & (~old_classification["pca"].astype(bool))
    ]
    if len(old_selected) != 1:
        raise ValueError("Không xác định duy nhất được metric classification pilot cũ.")
    old_classification_metrics = old_selected.iloc[0]
    rows.extend([
        {
            "metric": "GT-crop classification accuracy",
            "original_pilot_sequential": float(old_classification_metrics["accuracy"]),
            "reproduced_sequential": classification["accuracy"],
            "batch_pilot": classification["accuracy"],
        },
        {
            "metric": "GT-crop macro-F1 (legacy label scope)",
            "original_pilot_sequential": float(old_classification_metrics["macro_f1"]),
            "reproduced_sequential": classification["macro_f1_all_labels"],
            "batch_pilot": classification["macro_f1_all_labels"],
        },
    ])
    for metric in ("macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        rows.append({
            "metric": f"GT-crop classification {metric} (45 lớp có GT)",
            "original_pilot_sequential": np.nan,
            "reproduced_sequential": classification[metric],
            "batch_pilot": classification[metric],
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORT_DIR / "performance_comparison.csv", index=False, encoding="utf-8-sig")

    timing_macro = {
        "candidate_recall_macro_image": float(detection_frame["candidate_recall_iou50"].mean()),
        "candidate_precision_macro_image": float(detection_frame["candidate_precision_iou50"].mean()),
        "candidate_recall_micro": float(detection_frame["candidate_true_positive_iou50"].sum()
                                         / detection_frame["n_ground_truth"].sum()),
        "candidate_precision_micro": float(detection_frame["candidate_true_positive_iou50"].sum()
                                            / detection_frame["n_proposals"].sum()),
        "detection_precision_macro_image": float(detection_frame["detection_precision"].mean()),
        "detection_recall_macro_image": float(detection_frame["detection_recall"].mean()),
        "detection_f1_macro_image": float(detection_frame["detection_f1"].mean()),
        "detection_precision_micro": float(detection_frame["detection_true_positive_iou50"].sum()
                                           / max(detection_frame["foreground_predictions"].sum(), 1)),
        "detection_recall_micro": float(detection_frame["detection_true_positive_iou50"].sum()
                                        / max(detection_frame["n_ground_truth"].sum(), 1)),
        "average_proposals_per_image": float(detection_frame["n_proposals"].mean()),
    }
    detection_micro_p = timing_macro["detection_precision_micro"]
    detection_micro_r = timing_macro["detection_recall_micro"]
    timing_macro["detection_f1_micro"] = (
        2 * detection_micro_p * detection_micro_r / (detection_micro_p + detection_micro_r)
        if detection_micro_p + detection_micro_r else 0.0
    )
    timing_macro.update(classification)

    summary = {
        "mode": "stage4_batch_pilot",
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": 42,
        "images": {"train": len(images["train"]), "val": len(images["val"])},
        "classification_crops": {"train": int(len(np.load(DATA_DIR / "y_train.npy"))),
                                 "val": int(len(y_true))},
        "candidate_metrics": timing_macro,
        "errors": {
            str(key): int(value) for key, value in errors["case_type"].value_counts().items()
        } if not errors.empty else {},
        "classification_classes_evaluated": classification["classes_evaluated"],
        "classification_accuracy": classification["accuracy"],
        "classification_macro_precision": classification["macro_precision"],
        "classification_macro_recall": classification["macro_recall"],
        "classification_macro_f1": classification["macro_f1"],
        "classification_macro_f1_all_labels": classification["macro_f1_all_labels"],
        "classification_weighted_f1": classification["weighted_f1"],
        "test_accessed": False,
        "model_changed": False,
    }
    (output / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def write_final_report(
    audit_report: Path,
    profile_result: dict[str, Any],
    pilot_summary: dict[str, Any],
) -> None:
    audit_text = audit_report.read_text(encoding="utf-8")
    timing = profile_result["total_inference"]
    metrics = pilot_summary["candidate_metrics"]
    error_counts = pilot_summary["errors"]
    report = f"""# Stage 4 — Audit dữ liệu và tối ưu batch inference

## 1. Phân bố dữ liệu

Audit toàn bộ train/validation đã lưu tại [data_audit.md](data_audit.md), cùng các CSV và biểu đồ trong `reports/stage4/`. Không đọc ảnh/nhãn test.

{audit_text.split('## Annotation gốc', 1)[1].split('## Candidate training samples', 1)[0].strip()}

## 2. Batch inference và tính tương đương

- Tập đo: đúng {profile_result['images']} ảnh validation của pilot cũ; cùng candidate detector, HSV, NMS, candidate SVM và cấu hình RGB 32×32/RBF/không PCA.
- Mismatch nhãn: {profile_result['prediction_mismatches']}; sai khác decision score lớn nhất: {profile_result['max_absolute_score_difference']:.3g}.
- Candidate count khớp với pilot cũ: {profile_result['candidate_count_matches_old_pilot']}.
- Thời gian tuần tự: trung bình {timing['sequential_average_seconds']:.4f}s/ảnh, median {timing['sequential_median_seconds']:.4f}s/ảnh, tổng {timing['sequential_total_seconds']:.3f}s.
- Thời gian batch: trung bình {timing['batch_average_seconds']:.4f}s/ảnh, median {timing['batch_median_seconds']:.4f}s/ảnh, tổng {timing['batch_total_seconds']:.3f}s.
- Speedup đo được: {timing['speedup']:.2f}×. Xem `timing_comparison.csv` để biết thời gian từng công đoạn.

## 3. Pilot cùng tập ảnh

- Train/validation: {pilot_summary['images']['train']}/{pilot_summary['images']['val']} ảnh, seed 42; không huấn luyện lại hoặc thay model.
- Classification trên crop ground truth: {pilot_summary['classification_classes_evaluated']} lớp có ground truth; accuracy={pilot_summary['classification_accuracy']:.4f}, macro precision={pilot_summary['classification_macro_precision']:.4f}, macro recall={pilot_summary['classification_macro_recall']:.4f}, macro-F1={pilot_summary['classification_macro_f1']:.4f}, weighted-F1={pilot_summary['classification_weighted_f1']:.4f}.
- Macro-F1 cũ là {pilot_summary['classification_macro_f1_all_labels']:.4f} theo phạm vi nhãn gộp (các lớp xuất hiện ở ground truth hoặc dự đoán); macro-F1 theo 45 lớp có ground truth như yêu cầu là {pilot_summary['classification_macro_f1']:.4f}. Accuracy không đổi; đây là khác biệt về phạm vi tính macro, không phải thay đổi mô hình.
- Candidate recall@IoU 0,5 (macro trung bình theo ảnh)={metrics['candidate_recall_macro_image']:.4f}; candidate precision={metrics['candidate_precision_macro_image']:.4f}.
- End-to-end detection (macro theo ảnh): precision={metrics['detection_precision_macro_image']:.4f}, recall={metrics['detection_recall_macro_image']:.4f}, F1={metrics['detection_f1_macro_image']:.4f}.
- End-to-end detection (micro trên toàn bộ box): precision={metrics['detection_precision_micro']:.4f}, recall={metrics['detection_recall_micro']:.4f}, F1={metrics['detection_f1_micro']:.4f}.
- Proposal trung bình/ảnh={metrics['average_proposals_per_image']:.2f}.

## 4. So sánh pilot cũ và batch

`performance_comparison.csv` đối chiếu pilot gốc, chạy lại tuần tự và batch. Các metric có cùng phạm vi giữ nguyên; precision/recall/macro-F1/weighted-F1 mới được tính riêng trên 45 lớp có ground truth, trong khi pilot cũ chỉ lưu macro-F1 trên hợp các lớp ground truth và dự đoán. Candidate recall là chất lượng candidate generator, không phải classification trên crop GT hay detection end-to-end.

## 5. Rà soát lỗi

- Số trường hợp: {json.dumps(error_counts, ensure_ascii=False)}.
- Foreground proposal không khớp annotation được đánh dấu **chưa xác minh**, không mặc định là false positive.
- Xem `error_analysis/error_cases.csv` và các ảnh minh họa.

## 6. Kết luận

Batch inference có tương đương nhãn/score trong pilot và speedup đo được ở trên. Tuy nhiên, validation toàn cục thiếu lớp và candidate recall/precision còn hạn chế theo audit. Chưa khuyến nghị chạy full dataset ở bước này; trước đó cần quyết định cách xử lý lớp thiếu validation và cải thiện candidate detector. Không có full run hoặc truy cập test trong Stage 4 này.
"""
    (REPORT_DIR / "stage4_report.md").write_text(report, encoding="utf-8")


def main() -> int:
    args = parse_args()
    ensure_inputs()
    access_marker = ROOT / "reports" / "classical_cv" / "flatten_v2" / "final_test_access.json"
    if access_marker.exists():
        raise RuntimeError("Dừng: phát hiện cờ truy cập test đã tồn tại.")
    images = load_saved_pilot_images()
    models = load_models()
    if args.task == "profile":
        profile_result = run_profile(images, models)
        print(json.dumps(profile_result, ensure_ascii=False, indent=2))
        return 0

    profile_path = REPORT_DIR / "profile" / "profile_summary.json"
    if not profile_path.is_file():
        raise RuntimeError("Hoàn thành Task 2 profile trước khi chạy lại pilot.")
    profile_result = load_json(profile_path)
    pilot_summary = run_pilot(images, models, profile_result)
    write_final_report(REPORT_DIR / "data_audit.md", profile_result, pilot_summary)
    print(json.dumps(pilot_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

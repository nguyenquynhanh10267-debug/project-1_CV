"""Đánh giá và tinh chỉnh Candidate Generator trên pilot đã lưu của Stage 4."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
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
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts" / "classical_cv"
for _path in (SRC_DIR, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_image_processing as stage4_pipeline
from image_processing import (
    generate_candidate_proposals,
    non_maximum_suppression,
)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

REPORT_DIR = ROOT / "reports" / "stage5"
STAGE4_REPORT = ROOT / "reports" / "stage4"
STAGE4_PILOT = STAGE4_REPORT / "pilot_batch"
PILOT_DIR = ROOT / "data" / "processed" / "flatten_v2" / "pilot"
INTERIM_DIR = ROOT / "data" / "interim" / "classical_cv" / "flatten_v2" / "pilot"
MODEL_DIR = ROOT / "models" / "classical_cv" / "flatten_v2" / "pilot"
THRESHOLD_FILE = ROOT / "models" / "classical_cv" / "pilot" / "hsv_thresholds.yaml"
ANNOTATION_FILE = ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv"
IMAGE_ROOT = ROOT / "data" / "processed" / "detection" / "images"
SEED = 42
IOU_MATCH = 0.5


@dataclass(frozen=True)
class GeneratorConfig:
    morphology_mode: str = "open_close"
    kernel_size: int = 3
    morphology_iterations: int = 1
    min_side: int = 12
    min_contour_area: float = 18.0
    aspect_ratio_min: float = 0.5
    aspect_ratio_max: float = 2.0
    max_side_fraction: float | None = None
    nms_iou_threshold: float = 0.45


BASELINE_CONFIG = GeneratorConfig()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tuning Candidate Generator có kiểm soát.")
    parser.add_argument("--phase", choices=("baseline", "experiments"), default="baseline")
    return parser.parse_args()


def require_inputs() -> None:
    files = (
        STAGE4_PILOT / "detection_per_image.csv",
        PILOT_DIR / "selected_source_images.csv",
        INTERIM_DIR / "candidate_evaluation.csv",
        MODEL_DIR / "candidate_svm.joblib",
        MODEL_DIR / "candidate_config.json",
        THRESHOLD_FILE,
        ANNOTATION_FILE,
    )
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu đầu vào Stage 5:\n" + "\n".join(missing))


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"JSON phải chứa object: {path}")
    return value


def load_pilot() -> dict[str, list[str]]:
    run = load_json(STAGE4_REPORT / "profile" / "profile_summary.json")
    summary = load_json(ROOT / "reports" / "classical_cv" / "flatten_v2" / "pilot" / "run_summary.json")
    test_marker = ROOT / "reports" / "classical_cv" / "flatten_v2" / "final_test_access.json"
    if (
        run.get("images") != 30 or run.get("test_accessed")
        or summary.get("test_accessed") or test_marker.exists()
    ):
        raise ValueError("Chỉ được dùng pilot validation 30 ảnh; trạng thái test không hợp lệ.")
    selected = pd.read_csv(PILOT_DIR / "selected_source_images.csv", encoding="utf-8-sig")
    images = {
        split: selected.loc[selected["split"] == split, "filename"].astype(str).tolist()
        for split in ("train", "val")
    }
    if len(images["train"]) != 100 or len(images["val"]) != 30:
        raise ValueError("Danh sách pilot phải đúng 100 ảnh train và 30 ảnh validation.")
    if set(images["train"]) & set(images["val"]):
        raise ValueError("Danh sách ảnh pilot train/validation bị trùng.")
    return images


def load_annotations(images: dict[str, list[str]]) -> pd.DataFrame:
    split_by_name = {
        filename: split for split in ("train", "val") for filename in images[split]
    }
    rows = []
    with ANNOTATION_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"filename", "class_id", "xmin", "ymin", "xmax", "ymax"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("annotations_fixed.csv thiếu trường bbox.")
        for row in reader:
            split = split_by_name.get(row["filename"])
            if split is None:
                continue
            # Chỉ parse tọa độ sau khi xác nhận ảnh thuộc pilot train/validation.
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


def load_thresholds() -> tuple[dict[str, Any], dict[str, Any]]:
    with THRESHOLD_FILE.open(encoding="utf-8") as file:
        source = yaml.safe_load(file)
    thresholds = source.get("thresholds", source)
    if not isinstance(thresholds, dict) or not {"red", "blue", "yellow"}.issubset(thresholds):
        raise ValueError("HSV YAML thiếu cấu hình red/blue/yellow.")
    return copy.deepcopy(thresholds), source


def load_models() -> dict[str, Any]:
    config = load_json(MODEL_DIR / "candidate_config.json")
    if config.get("preprocessing", {}).get("name") != "rgb_32":
        raise ValueError("Candidate SVM Stage 4 không đúng preprocessing RGB 32×32.")
    if config.get("preprocessing", {}).get("kernel") != "rbf":
        raise ValueError("Candidate SVM Stage 4 không đúng kernel RBF.")
    return {
        "model": joblib.load(MODEL_DIR / "candidate_svm.joblib"),
        "scaler": joblib.load(MODEL_DIR / "candidate_scaler.joblib")
        if (MODEL_DIR / "candidate_scaler.joblib").is_file() else None,
        "pca": joblib.load(MODEL_DIR / "candidate_pca.joblib")
        if (MODEL_DIR / "candidate_pca.joblib").is_file() else None,
        "variant": config["preprocessing"],
        "background_id": int(config["background_class_id"]),
    }


def image_path(split: str, filename: str) -> Path:
    return IMAGE_ROOT / split / filename


def read_image(split: str, filename: str) -> np.ndarray:
    image = cv2.imread(str(image_path(split, filename)), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise OSError(f"Không đọc được ảnh {split}/{filename}.")
    return image


def box_iou(box_a: dict[str, Any], box_b: dict[str, Any]) -> float:
    return stage4_pipeline.iou_xywh(box_a, box_b)


def match_boxes(
    proposals: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> tuple[dict[int, int], set[int]]:
    matched: dict[int, int] = {}
    used_gt: set[int] = set()
    for candidate_index in sorted(
        range(len(proposals)), key=lambda index: proposals[index]["score"], reverse=True
    ):
        overlaps = [
            (box_iou(proposals[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(ground_truth)
            if gt_index not in used_gt
        ]
        best_iou, gt_index = max(overlaps, default=(0.0, -1))
        if best_iou >= IOU_MATCH:
            matched[candidate_index] = gt_index
            used_gt.add(gt_index)
    return matched, used_gt


def metric_row(
    filename: str,
    proposals: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    image: np.ndarray,
    elapsed: float,
) -> tuple[dict[str, Any], dict[int, int], set[int]]:
    matched, matched_gt = match_boxes(proposals, ground_truth)
    true_positive = len(matched)
    recall = true_positive / len(ground_truth) if ground_truth else float("nan")
    precision = true_positive / len(proposals) if proposals else 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    row = {
        "filename": filename,
        "n_ground_truth": len(ground_truth),
        "n_proposals": len(proposals),
        "candidate_true_positive_iou50": true_positive,
        "candidate_recall_iou50": recall,
        "candidate_precision_iou50": precision,
        "unmatched_proposals_for_review": len(proposals) - true_positive,
        "image_brightness": brightness,
        "image_blur_score": blur_score,
        "processing_seconds": elapsed,
    }
    return row, matched, matched_gt


def class_summary(
    per_image: pd.DataFrame,
    detail_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if per_image.empty:
        raise ValueError("Pilot validation không có ảnh được đánh giá.")
    tp = int(per_image["candidate_true_positive_iou50"].sum())
    n_gt = int(per_image["n_ground_truth"].sum())
    n_candidates = int(per_image["n_proposals"].sum())
    macro_recall = float(per_image["candidate_recall_iou50"].mean())
    macro_precision = float(per_image["candidate_precision_iou50"].mean())
    image_f1 = (
        2 * per_image["candidate_precision_iou50"] * per_image["candidate_recall_iou50"]
        / (per_image["candidate_precision_iou50"] + per_image["candidate_recall_iou50"]).replace(0, np.nan)
    ).fillna(0.0)
    macro_f1 = float(image_f1.mean())
    detail = pd.DataFrame(detail_rows)
    size_recall: dict[str, float] = {}
    if not detail.empty:
        for label in ("<16", "16-32", "32-64", ">=64"):
            subset = detail[detail["size_group"] == label]
            safe_label = label.replace("-", "_").replace("<", "lt").replace(">=", "ge")
            size_recall[f"ground_truth_size_{safe_label}"] = int(len(subset))
            size_recall[f"recall_size_{label.replace('-', '_').replace('<', 'lt').replace('>=', 'ge')}"] = (
                float(subset["matched"].mean()) if len(subset) else float("nan")
            )
    brightness_recall = {}
    for label in ("dark", "normal", "bright"):
        subset = per_image[per_image["brightness_group"] == label]
        brightness_recall[f"image_count_{label}"] = int(len(subset))
        brightness_recall[f"recall_{label}_images"] = (
            float(subset["candidate_recall_iou50"].mean()) if len(subset) else float("nan")
        )
    return {
        "images": int(len(per_image)),
        "ground_truth": n_gt,
        "candidates": n_candidates,
        "ground_truth_matched_pre_nms": int(per_image["n_gt_matched_pre_nms"].sum()),
        "ground_truth_lost_after_nms": int(per_image["n_gt_lost_after_nms"].sum()),
        "micro_candidate_recall_iou50": tp / n_gt if n_gt else float("nan"),
        "micro_candidate_precision_iou50": tp / n_candidates if n_candidates else 0.0,
        "macro_candidate_recall_iou50": macro_recall,
        "macro_candidate_precision_iou50": macro_precision,
        "macro_candidate_f1_iou50": macro_f1,
        "proposals_per_image": float(per_image["n_proposals"].mean()),
        "unmatched_proposals_for_review": int(per_image["unmatched_proposals_for_review"].sum()),
        "average_generator_seconds_per_image": float(per_image["processing_seconds"].mean()),
        "median_generator_seconds_per_image": float(per_image["processing_seconds"].median()),
        **size_recall,
        **brightness_recall,
    }


def ground_truth_rows(
    annotations: pd.DataFrame,
    split: str,
    filename: str,
) -> list[dict[str, Any]]:
    rows = annotations[
        (annotations["split"] == split) & (annotations["filename"] == filename)
    ]
    return [stage4_pipeline.xyxy_to_xywh(row) for _, row in rows.iterrows()]


def evaluate_configuration(
    images: list[str],
    annotations: pd.DataFrame,
    thresholds: dict[str, Any],
    config: GeneratorConfig,
    *,
    split: str = "val",
    collect_traces: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    per_image: list[dict[str, Any]] = []
    gt_details: list[dict[str, Any]] = []
    traces: dict[str, Any] = {}
    for filename in tqdm(images, desc=f"Candidate {config}", leave=False):
        image = read_image(split, filename)
        diagnostics: dict[str, Any] | None = {} if collect_traces else None
        started = time.perf_counter()
        raw = generate_candidate_proposals(
            image,
            thresholds,
            morphology_mode=config.morphology_mode,
            kernel_size=config.kernel_size,
            morphology_iterations=config.morphology_iterations,
            min_side=config.min_side,
            min_contour_area=config.min_contour_area,
            aspect_ratio_min=config.aspect_ratio_min,
            aspect_ratio_max=config.aspect_ratio_max,
            max_side_fraction=config.max_side_fraction,
            diagnostics=diagnostics,
        )
        proposals = non_maximum_suppression(raw, config.nms_iou_threshold)
        elapsed = time.perf_counter() - started
        gts = ground_truth_rows(annotations, split, filename)
        row, matched, matched_gt = metric_row(filename, proposals, gts, image, elapsed)
        _, pre_nms_matched_gt = match_boxes(raw, gts)
        row["n_pre_nms_proposals"] = len(raw)
        row["n_gt_matched_pre_nms"] = len(pre_nms_matched_gt)
        row["n_gt_lost_after_nms"] = len(pre_nms_matched_gt - matched_gt)
        per_image.append(row)
        for gt_index, gt in enumerate(gts):
            min_edge = min(gt["w"], gt["h"])
            size_group = "<16" if min_edge < 16 else "16-32" if min_edge < 32 else "32-64" if min_edge < 64 else ">=64"
            best_iou = max((box_iou(proposal, gt) for proposal in proposals), default=0.0)
            gt_details.append({
                "filename": filename,
                "gt_index": gt_index,
                "class_id": int(gt["class_id"]),
                "gt_x": gt["x"], "gt_y": gt["y"],
                "gt_w": gt["w"], "gt_h": gt["h"],
                "min_edge_px": min_edge,
                "size_group": size_group,
                "matched": gt_index in matched_gt,
                "best_candidate_iou": best_iou,
            })
        if diagnostics is not None:
            traces[filename] = {
                "image": image,
                "raw_candidates": raw,
                "candidates": proposals,
                "ground_truth": gts,
                "matched": matched,
                "matched_gt": matched_gt,
                "diagnostics": diagnostics,
            }
    per_image_frame = pd.DataFrame(per_image)
    per_image_frame["brightness_group"] = pd.cut(
        per_image_frame["image_brightness"],
        bins=[-np.inf, 80, 150, np.inf],
        labels=["dark", "normal", "bright"],
        right=False,
    ).astype(str)
    return per_image_frame, gt_details, traces


def experiment_configs(
    base_thresholds: dict[str, Any],
    selected: dict[str, Any],
) -> list[dict[str, Any]]:
    active_thresholds = copy.deepcopy(selected["thresholds"])
    active_config: GeneratorConfig = selected["config"]
    experiments: list[dict[str, Any]] = []

    def add(
        stage: str,
        name: str,
        thresholds: dict[str, Any],
        config: GeneratorConfig,
        changed: str,
    ) -> None:
        experiments.append({
            "stage": stage, "name": name, "thresholds": copy.deepcopy(thresholds),
            "config": config, "changed": changed,
        })

    # Mỗi biến thể dưới đây chỉ thay một trục HSV.
    for name in ("hue_plus_2", "s_minus_10", "v_minus_10"):
        adjusted = copy.deepcopy(active_thresholds)
        for color, params in adjusted.items():
            if name == "hue_plus_2":
                params["h_ranges"] = [
                    [max(0, int(low) - 2), min(179, int(high) + 2)]
                    for low, high in params["h_ranges"]
                ]
            elif name == "s_minus_10":
                params["s_min"] = max(0, int(params["s_min"]) - 10)
            else:
                params["v_min"] = max(0, int(params["v_min"]) - 10)
        add("HSV", name, adjusted, active_config, name)

    morphology_variants = (
        ("morph_none", {"morphology_mode": "none"}),
        ("morph_open_only", {"morphology_mode": "open_only"}),
        ("morph_close_only", {"morphology_mode": "close_only"}),
        ("morph_kernel_5", {"kernel_size": 5}),
        ("morph_iterations_2", {"morphology_iterations": 2}),
    )
    for name, changes in morphology_variants:
        add(
            "Morphology", name, active_thresholds,
            GeneratorConfig(**{**asdict(active_config), **changes}), str(changes),
        )

    geometry_variants = (
        ("geometry_min_side_8", {"min_side": 8}),
        ("geometry_area_8", {"min_contour_area": 8.0}),
        ("geometry_aspect_wide", {"aspect_ratio_min": 0.35, "aspect_ratio_max": 2.8}),
        ("geometry_max_side_half_frame", {"max_side_fraction": 0.5}),
    )
    for name, changes in geometry_variants:
        add(
            "Geometry", name, active_thresholds,
            GeneratorConfig(**{**asdict(active_config), **changes}), str(changes),
        )

    for threshold in (0.30, 0.60):
        config = GeneratorConfig(**{
            **asdict(active_config), "nms_iou_threshold": threshold,
        })
        add("NMS", f"nms_{threshold:.2f}", active_thresholds, config, f"nms_iou_threshold={threshold}")
    return experiments


def choose_next(
    current: dict[str, Any],
    candidates: list[dict[str, Any]],
    baseline_summary: dict[str, float],
) -> dict[str, Any]:
    """Chỉ nhận thay đổi đạt tiêu chí so với baseline."""
    baseline_recall = baseline_summary["macro_candidate_recall_iou50"]
    baseline_proposals = baseline_summary["proposals_per_image"]
    eligible = [
        item for item in candidates
        if item["summary"]["macro_candidate_recall_iou50"] >= baseline_recall
        and item["summary"]["proposals_per_image"] <= baseline_proposals * 1.20
    ]
    if not eligible:
        return current
    eligible.sort(key=lambda item: (
        item["summary"]["macro_candidate_f1_iou50"],
        item["summary"]["macro_candidate_recall_iou50"],
        item["summary"]["macro_candidate_precision_iou50"],
        -item["summary"]["proposals_per_image"],
        -item["summary"]["average_generator_seconds_per_image"],
    ), reverse=True)
    best = eligible[0]
    score = best["summary"]["macro_candidate_f1_iou50"]
    current_score = current["summary"]["macro_candidate_f1_iou50"]
    recall_gain = (
        best["summary"]["macro_candidate_recall_iou50"]
        - current["summary"]["macro_candidate_recall_iou50"]
    )
    precision_gain = (
        best["summary"]["macro_candidate_precision_iou50"]
        - current["summary"]["macro_candidate_precision_iou50"]
    )
    proposal_gain = (
        current["summary"]["proposals_per_image"]
        - best["summary"]["proposals_per_image"]
    )
    if score > current_score and (recall_gain > 1e-12 or precision_gain > 1e-12 or proposal_gain > 1e-12):
        return best
    return current


def save_baseline(
    images: dict[str, list[str]],
    annotations: pd.DataFrame,
    thresholds: dict[str, Any],
    threshold_source: dict[str, Any],
) -> dict[str, Any]:
    output = REPORT_DIR / "baseline"
    output.mkdir(parents=True, exist_ok=True)
    per_image, details, traces = evaluate_configuration(
        images["val"], annotations, thresholds, BASELINE_CONFIG,
    )
    stage4 = pd.read_csv(STAGE4_PILOT / "detection_per_image.csv", encoding="utf-8-sig")
    comparison = per_image.merge(
        stage4[["filename", "n_proposals", "candidate_true_positive_iou50",
                "candidate_recall_iou50", "candidate_precision_iou50"]],
        on="filename", suffixes=("_stage5", "_stage4"), validate="one_to_one",
    )
    if len(comparison) != 30:
        raise AssertionError("Baseline phải chứa đúng 30 ảnh validation cũ.")
    if not (
        (comparison["n_proposals_stage5"] == comparison["n_proposals_stage4"]).all()
        and (comparison["candidate_true_positive_iou50_stage5"]
             == comparison["candidate_true_positive_iou50_stage4"]).all()
    ):
        raise AssertionError("Baseline candidate outputs không khớp Stage 4.")
    summary = class_summary(per_image, details)
    summary.update({
        "threshold_source": "models/classical_cv/pilot/hsv_thresholds.yaml",
        "threshold_generated_from_train_images": threshold_source.get("source_images"),
        "threshold_sampled_pixels": {
            color: threshold_source["thresholds"][color].get("sampled_pixels")
            for color in ("red", "blue", "yellow")
        },
        "adaptive_brightness_in_yaml_but_not_applied": "adaptive_brightness" in threshold_source,
        "configuration": asdict(BASELINE_CONFIG),
        "test_accessed": False,
    })
    per_image.to_csv(output / "per_image.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(details).to_csv(output / "ground_truth_detail.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(REPORT_DIR / "baseline_metrics.csv", index=False, encoding="utf-8-sig")
    (output / "baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"thresholds": thresholds, "config": BASELINE_CONFIG, "summary": summary}


def train_hsv_distribution(
    images: dict[str, list[str]],
    annotations: pd.DataFrame,
    thresholds: dict[str, Any],
) -> pd.DataFrame:
    # Chỉ dùng 100 ảnh train đã lưu trong pilot; không quét train đầy đủ.
    records = []
    train_names = set(images["train"])
    train_boxes = annotations[
        (annotations["split"] == "train") & annotations["filename"].isin(train_names)
    ]
    for filename in tqdm(sorted(train_names), desc="Phân tích màu train pilot", leave=False):
        image = read_image("train", filename)
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2HSV)
        boxes = train_boxes[train_boxes["filename"] == filename]
        for _, row in boxes.iterrows():
            x1, y1 = max(0, int(row["xmin"])), max(0, int(row["ymin"]))
            x2, y2 = min(image.shape[1], int(np.ceil(row["xmax"]))), min(image.shape[0], int(np.ceil(row["ymax"])))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = hsv[y1:y2, x1:x2]
            pixels = crop.reshape(-1, 3)
            coverage = {}
            for color, params in thresholds.items():
                color_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
                for low, high in params["h_ranges"]:
                    color_mask |= cv2.inRange(
                        crop,
                        np.array([int(low), int(params["s_min"]), int(params["v_min"])]),
                        np.array([int(high), 255, 255]),
                    )
                coverage[f"{color}_coverage"] = float(np.mean(color_mask > 0))
            records.append({
                "filename": filename,
                "class_id": int(row["class_id"]),
                "bbox_area_px": int(pixels.shape[0]),
                "hue_median": float(np.median(pixels[:, 0])),
                "saturation_median": float(np.median(pixels[:, 1])),
                "value_median": float(np.median(pixels[:, 2])),
                "hue_p10": float(np.percentile(pixels[:, 0], 10)),
                "hue_p90": float(np.percentile(pixels[:, 0], 90)),
                **coverage,
            })
    result = pd.DataFrame(records)
    result.to_csv(REPORT_DIR / "train_hsv_distribution.csv", index=False, encoding="utf-8-sig")
    return result


def run_experiments(
    images: dict[str, list[str]],
    annotations: pd.DataFrame,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    if (REPORT_DIR / "experiment_results.csv").exists():
        raise FileExistsError("Stage 5 experiments đã tồn tại; không ghi đè.")
    current = baseline
    results: list[dict[str, Any]] = []
    per_experiment = REPORT_DIR / "experiments"
    per_experiment.mkdir(parents=True, exist_ok=False)
    for stage in ("HSV", "Morphology", "Geometry", "NMS"):
        configs = experiment_configs(baseline["thresholds"], current)
        stage_candidates = []
        for experiment in [item for item in configs if item["stage"] == stage]:
            folder = per_experiment / experiment["name"]
            folder.mkdir()
            per_image, details, _ = evaluate_configuration(
                images["val"], annotations, experiment["thresholds"], experiment["config"],
            )
            summary = class_summary(per_image, details)
            summary.update({
                "stage": stage,
                "experiment": experiment["name"],
                "changed_parameter": experiment["changed"],
                "hsv_thresholds": json.dumps(experiment["thresholds"], ensure_ascii=False),
                **{f"config_{key}": value for key, value in asdict(experiment["config"]).items()},
                "test_accessed": False,
            })
            per_image.to_csv(folder / "per_image.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(details).to_csv(folder / "ground_truth_detail.csv", index=False, encoding="utf-8-sig")
            (folder / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            candidate = {
                "name": experiment["name"], "stage": stage,
                "thresholds": experiment["thresholds"], "config": experiment["config"],
                "summary": summary,
                "changes": current.get("changes", []) + [experiment["name"]],
            }
            stage_candidates.append(candidate)
            results.append(summary)
        current = choose_next(current, stage_candidates, baseline["summary"])
        logging.info(
            "%s: chọn cấu hình tích lũy %s (recall=%.4f, precision=%.4f, proposals=%.2f/ảnh)",
            stage, "+".join(current.get("changes", [])) or "baseline",
            current["summary"]["macro_candidate_recall_iou50"],
            current["summary"]["macro_candidate_precision_iou50"],
            current["summary"]["proposals_per_image"],
        )
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(REPORT_DIR / "experiment_results.csv", index=False, encoding="utf-8-sig")
    selected = {
        "name": "+".join(current.get("changes", [])) or "baseline",
        "stage": "cumulative",
        "applied_experiments": current.get("changes", []),
        "thresholds": current["thresholds"],
        "config": asdict(current["config"]),
        "metrics": current["summary"],
        "selection_rule": (
            "Từng nhóm thay đổi chỉ được nhận nếu macro recall không thấp hơn baseline, "
            "proposal count <= 1.20x baseline, macro-F1 cải thiện; tie-break theo recall, "
            "precision, số proposal và thời gian. Nếu không đủ điều kiện thì giữ config trước."
        ),
        "pilot_only_warning": "Chỉ 30 ảnh validation pilot; không kết luận tổng quát hóa.",
    }
    (REPORT_DIR / "selected_generator_config.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "name": "+".join(current.get("changes", [])) or "baseline",
        "thresholds": current["thresholds"],
        "config": current["config"],
        "summary": current["summary"],
    }


def analyze_misses(
    images: list[str],
    annotations: pd.DataFrame,
    thresholds: dict[str, Any],
    config: GeneratorConfig,
    output: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    image_meta = []
    figures = REPORT_DIR / "figures" / "comparison"
    figures.mkdir(parents=True, exist_ok=True)
    for filename in tqdm(images, desc="Phân tích GT bị miss", leave=False):
        image = read_image("val", filename)
        trace: dict[str, Any] = {}
        raw = generate_candidate_proposals(
            image, thresholds,
            morphology_mode=config.morphology_mode,
            kernel_size=config.kernel_size,
            morphology_iterations=config.morphology_iterations,
            min_side=config.min_side,
            min_contour_area=config.min_contour_area,
            aspect_ratio_min=config.aspect_ratio_min,
            aspect_ratio_max=config.aspect_ratio_max,
            max_side_fraction=config.max_side_fraction,
            diagnostics=trace,
        )
        proposals = non_maximum_suppression(raw, config.nms_iou_threshold)
        gts = ground_truth_rows(annotations, "val", filename)
        raw_mask_boxes: list[dict[str, Any]] = []
        morph_mask_boxes: list[dict[str, Any]] = []
        for color in ("red", "blue", "yellow"):
            for suffix, target in (("raw", raw_mask_boxes), ("morph", morph_mask_boxes)):
                mask = trace["masks"][f"{color}_{suffix}"]
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    x, y, width, height = cv2.boundingRect(contour)
                    target.append({
                        "x": x, "y": y, "w": width, "h": height,
                        "score": 0.0, "color": color,
                    })
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        missed_for_image = []
        for gt_index, gt in enumerate(gts):
            best_after = max((box_iou(candidate, gt) for candidate in proposals), default=0.0)
            if best_after >= IOU_MATCH:
                continue
            best_rawmask = max((box_iou(candidate, gt) for candidate in raw_mask_boxes), default=0.0)
            best_morphmask = max((box_iou(candidate, gt) for candidate in morph_mask_boxes), default=0.0)
            best_geometry = max((box_iou(candidate, gt) for candidate in raw), default=0.0)
            diagnostics = trace["contours"]
            rejected = [
                item for item in diagnostics
                if not item["passed_geometry"] and box_iou(item, gt) >= IOU_MATCH
            ]
            matched_pre_nms = any(box_iou(candidate, gt) >= IOU_MATCH for candidate in raw)
            max_coverage = 0.0
            max_morph_coverage = 0.0
            x1, y1 = max(0, int(gt["x"])), max(0, int(gt["y"]))
            x2 = min(image.shape[1], int(np.ceil(gt["x"] + gt["w"])))
            y2 = min(image.shape[0], int(np.ceil(gt["y"] + gt["h"])))
            gt_crop_gray = gray[y1:y2, x1:x2]
            gt_brightness = float(gt_crop_gray.mean()) if gt_crop_gray.size else float("nan")
            gt_blur_score = (
                float(cv2.Laplacian(gt_crop_gray, cv2.CV_64F).var())
                if gt_crop_gray.shape[0] >= 3 and gt_crop_gray.shape[1] >= 3
                else float("nan")
            )
            for color in ("red", "blue", "yellow"):
                max_coverage = max(
                    max_coverage,
                    float(np.mean(trace["masks"][f"{color}_raw"][y1:y2, x1:x2] > 0)),
                )
                max_morph_coverage = max(
                    max_morph_coverage,
                    float(np.mean(trace["masks"][f"{color}_morph"][y1:y2, x1:x2] > 0)),
                )
            if matched_pre_nms:
                reason, confidence = "nms_suppression", "high"
            elif rejected:
                reason, confidence = "geometric_filter", "high"
            elif best_morphmask < IOU_MATCH and best_rawmask >= IOU_MATCH:
                reason, confidence = "morphology_or_contour_change", "medium"
            elif max_coverage < 0.05:
                reason, confidence = "low_hsv_mask_coverage_possible", "low"
            elif best_geometry < IOU_MATCH:
                reason, confidence = "contour_fragmentation_or_ambiguous", "low"
            else:
                reason, confidence = "unresolved", "low"
            min_edge = min(gt["w"], gt["h"])
            tags = []
            if min_edge < 16:
                tags.append("small_sign_lt_16px")
            elif min_edge < 32:
                tags.append("small_sign_lt_32px")
            if gt_brightness < 80:
                tags.append("dark_gt_region")
            if np.isfinite(gt_blur_score) and gt_blur_score < 50:
                tags.append("low_gt_laplacian_variance_proxy")
            record = {
                "filename": filename, "gt_index": gt_index,
                "class_id": int(gt["class_id"]),
                "gt_x": gt["x"], "gt_y": gt["y"], "gt_w": gt["w"], "gt_h": gt["h"],
                "min_edge_px": min_edge, "image_brightness": brightness,
                "image_blur_score": blur_score,
                "gt_crop_mean_brightness": gt_brightness,
                "gt_crop_laplacian_variance": gt_blur_score,
                "raw_hsv_mask_max_coverage": max_coverage,
                "morph_hsv_mask_max_coverage": max_morph_coverage,
                "best_raw_mask_contour_iou": best_rawmask,
                "best_morph_contour_iou": best_morphmask,
                "best_pre_nms_candidate_iou": best_geometry,
                "best_post_nms_candidate_iou": best_after,
                "geometry_rejected_contour_iou50": bool(rejected),
                "possible_primary_cause": reason,
                "evidence_confidence": confidence,
                "possible_tags": ";".join(tags),
                "cause_is_not_conclusive": confidence != "high",
                "review_note": (
                    "Đây là proxy từ mask/contour/box; xác nhận nguyên nhân cần xem ảnh minh họa."
                ),
            }
            rows.append(record)
            missed_for_image.append(record)
        if missed_for_image:
            image_meta.append((filename, image, gts, proposals, missed_for_image))
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    for index, (filename, image, gts, proposals, missed) in enumerate(image_meta):
        canvas = image.copy()
        for gt in gts:
            stage4_pipeline.draw_box(canvas, gt, (0, 255, 0), f"GT {int(gt['class_id'])}")
        matched_candidates, _ = match_boxes(proposals, gts)
        for candidate_index, candidate in enumerate(proposals):
            color = (0, 165, 255)
            label = "candidate chưa ghép"
            if candidate_index in matched_candidates:
                color, label = (255, 0, 0), "candidate matched"
            stage4_pipeline.draw_box(canvas, candidate, color, label)
        destination = figures / f"miss_{index:02d}_{Path(filename).stem}.jpg"
        if not cv2.imwrite(str(destination), canvas):
            raise OSError(f"Không ghi được hình minh họa {destination}.")
    summary = {
        "missed_ground_truth_count": int(len(result)),
        "by_possible_primary_cause": (
            result["possible_primary_cause"].value_counts().to_dict() if not result.empty else {}
        ),
        "small_under_16": int((result["min_edge_px"] < 16).sum()) if not result.empty else 0,
        "dark_image": int((result["image_brightness"] < 80).sum()) if not result.empty else 0,
        "dark_gt_region": int((result["gt_crop_mean_brightness"] < 80).sum()) if not result.empty else 0,
        "low_blur_proxy_gt_region": int(
            (result["gt_crop_laplacian_variance"] < 50).sum()
        ) if not result.empty else 0,
        "unresolved_or_low_confidence": int(
            (result["evidence_confidence"] == "low").sum()
        ) if not result.empty else 0,
    }
    return result, summary


def save_visualizations(
    traces: dict[str, Any],
    output_root: Path,
) -> None:
    directories = {
        name: output_root / name
        for name in ("hsv_masks", "morphology", "contours", "candidates", "comparison")
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    items = list(traces.items())
    if not items:
        return
    brightness_values = []
    gt_counts = []
    min_edges = []
    raw_counts = []
    for filename, trace in items:
        gray = cv2.cvtColor(trace["image"], cv2.COLOR_BGR2GRAY)
        brightness_values.append(float(gray.mean()))
        gt_counts.append(len(trace["ground_truth"]))
        min_edges.append(min((min(gt["w"], gt["h"]) for gt in trace["ground_truth"]), default=float("inf")))
        raw_counts.append(len(trace["raw_candidates"]))
    median_brightness = float(np.median(brightness_values))
    choices = {
        "normal": int(np.argmin([abs(value - median_brightness) for value in brightness_values])),
        "dark": int(np.argmin(brightness_values)),
        "small": int(np.argmin(min_edges)),
        "multiple": int(np.argmax(gt_counts)),
        "complex": int(np.argmax(raw_counts)),
    }
    representatives: dict[str, tuple[str, Any]] = {}
    for role, index in choices.items():
        filename, trace = items[index]
        representatives.setdefault(filename, (role, trace))

    for filename, (role, trace) in representatives.items():
        stem = f"{role}_{Path(filename).stem}"
        image = trace["image"]
        masks = trace["diagnostics"]["masks"]
        figure, axes = plt.subplots(1, 4, figsize=(18, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Ảnh gốc")
        for axis, color in zip(axes[1:], ("red", "blue", "yellow")):
            axis.imshow(masks[f"{color}_raw"], cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"HSV mask {color}")
        for axis in axes:
            axis.axis("off")
        figure.suptitle(f"HSV masks — {role} — {filename}")
        figure.tight_layout()
        figure.savefig(directories["hsv_masks"] / f"{stem}.png", dpi=150)
        plt.close(figure)

        raw_union = np.zeros(image.shape[:2], dtype=np.uint8)
        morph_union = np.zeros_like(raw_union)
        for color in ("red", "blue", "yellow"):
            raw_union |= masks[f"{color}_raw"]
            morph_union |= masks[f"{color}_morph"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); axes[0].set_title("Ảnh gốc")
        axes[1].imshow(raw_union, cmap="gray"); axes[1].set_title("Mask trước morphology")
        axes[2].imshow(morph_union, cmap="gray"); axes[2].set_title("Sau opening/closing")
        for axis in axes: axis.axis("off")
        fig.suptitle(f"Morphology — {role} — {filename}")
        fig.tight_layout(); fig.savefig(directories["morphology"] / f"{stem}.png", dpi=150); plt.close(fig)

        contours_image = image.copy()
        all_contours = []
        for color in ("red", "blue", "yellow"):
            contours, _ = cv2.findContours(
                masks[f"{color}_morph"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            all_contours.extend(contours)
        cv2.drawContours(contours_image, all_contours, -1, (0, 255, 255), 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); axes[0].set_title("Ảnh gốc")
        axes[1].imshow(cv2.cvtColor(contours_image, cv2.COLOR_BGR2RGB)); axes[1].set_title("Contours sau morphology")
        for axis in axes: axis.axis("off")
        fig.suptitle(f"Contours — {role} — {filename}")
        fig.tight_layout(); fig.savefig(directories["contours"] / f"{stem}.png", dpi=150); plt.close(fig)

        pre_nms = image.copy()
        post_nms = image.copy()
        for candidate in trace["raw_candidates"]:
            stage4_pipeline.draw_box(pre_nms, candidate, (255, 0, 0), "pre-NMS")
        for candidate in trace["candidates"]:
            stage4_pipeline.draw_box(post_nms, candidate, (255, 0, 0), "post-NMS")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].imshow(cv2.cvtColor(pre_nms, cv2.COLOR_BGR2RGB)); axes[0].set_title(f"Trước NMS ({len(trace['raw_candidates'])})")
        axes[1].imshow(cv2.cvtColor(post_nms, cv2.COLOR_BGR2RGB)); axes[1].set_title(f"Sau NMS ({len(trace['candidates'])})")
        for axis in axes: axis.axis("off")
        fig.suptitle(f"Candidates — {role} — {filename}")
        fig.tight_layout(); fig.savefig(directories["candidates"] / f"{stem}.png", dpi=150); plt.close(fig)

        comparison = image.copy()
        for gt in trace["ground_truth"]:
            stage4_pipeline.draw_box(comparison, gt, (0, 255, 0), f"GT {int(gt['class_id'])}")
        for candidate_index, candidate in enumerate(trace["candidates"]):
            matched = candidate_index in trace["matched"]
            color = (255, 0, 0) if matched else (0, 165, 255)
            label = "candidate matched" if matched else "candidate unmatched — cần rà soát"
            stage4_pipeline.draw_box(comparison, candidate, color, label)
        if not cv2.imwrite(str(directories["comparison"] / f"{stem}.jpg"), comparison):
            raise OSError(f"Không ghi được ảnh so sánh cho {filename}.")


def evaluate_end_to_end(
    images: list[str],
    annotations: pd.DataFrame,
    selected: dict[str, Any],
    models: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for filename in tqdm(images, desc="End-to-end SVM trên validation pilot"):
        started = time.perf_counter()
        image = read_image("val", filename)
        raw = generate_candidate_proposals(
            image, selected["thresholds"],
            morphology_mode=selected["config"].morphology_mode,
            kernel_size=selected["config"].kernel_size,
            morphology_iterations=selected["config"].morphology_iterations,
            min_side=selected["config"].min_side,
            min_contour_area=selected["config"].min_contour_area,
            aspect_ratio_min=selected["config"].aspect_ratio_min,
            aspect_ratio_max=selected["config"].aspect_ratio_max,
            max_side_fraction=selected["config"].max_side_fraction,
        )
        proposals = non_maximum_suppression(raw, selected["config"].nms_iou_threshold)
        crops = [stage4_pipeline.crop_box(image, candidate) for candidate in proposals]
        predictions = stage4_pipeline.classify_regions_batch(
            crops, models["model"], models["scaler"], models["pca"], models["variant"]
        )
        gt = ground_truth_rows(annotations, "val", filename)
        candidate_row, candidate_matches, candidate_gt = metric_row(
            filename, proposals, gt, image, time.perf_counter() - started
        )
        foreground = [
            (index, prediction) for index, prediction in enumerate(predictions)
            if prediction is not None and prediction[0] != models["background_id"]
        ]
        foreground.sort(key=lambda item: item[1][1], reverse=True)
        matched_gt: set[int] = set()
        detection_tp = 0
        for index, prediction in foreground:
            choices = [
                (box_iou(proposals[index], gt_box), gt_index)
                for gt_index, gt_box in enumerate(gt)
                if gt_index not in matched_gt and int(gt_box["class_id"]) == int(prediction[0])
            ]
            overlap, gt_index = max(choices, default=(0.0, -1))
            if overlap >= IOU_MATCH:
                detection_tp += 1
                matched_gt.add(gt_index)
        detection_precision = detection_tp / len(foreground) if foreground else 0.0
        detection_recall = detection_tp / len(gt) if gt else float("nan")
        detection_f1 = (
            2 * detection_precision * detection_recall / (detection_precision + detection_recall)
            if detection_precision + detection_recall > 0 else 0.0
        )
        rows.append({
            **candidate_row,
            "n_foreground_predictions": len(foreground),
            "detection_true_positive_iou50": detection_tp,
            "detection_precision": detection_precision,
            "detection_recall": detection_recall,
            "detection_f1": detection_f1,
            "candidate_matched_but_svm_error": sum(
                1 for index, gt_index in candidate_matches.items()
                if predictions[index] is None
                or predictions[index][0] != int(gt[gt_index]["class_id"])
            ),
            "candidate_matched_but_svm_background": sum(
                1 for index in candidate_matches
                if predictions[index] is not None
                and predictions[index][0] == models["background_id"]
            ),
            "candidate_matched_but_svm_wrong_class": sum(
                1 for index, gt_index in candidate_matches.items()
                if predictions[index] is not None
                and predictions[index][0] != models["background_id"]
                and predictions[index][0] != int(gt[gt_index]["class_id"])
            ),
            "ground_truth_without_candidate": len(gt) - len(candidate_gt),
        })
    frame = pd.DataFrame(rows)
    aggregate = {
        "images": len(frame),
        "candidate_recall_macro": float(frame["candidate_recall_iou50"].mean()),
        "candidate_recall_micro": float(frame["candidate_true_positive_iou50"].sum() / frame["n_ground_truth"].sum()),
        "candidate_precision_macro": float(frame["candidate_precision_iou50"].mean()),
        "candidate_precision_micro": float(frame["candidate_true_positive_iou50"].sum() / max(frame["n_proposals"].sum(), 1)),
        "detection_precision_macro": float(frame["detection_precision"].mean()),
        "detection_recall_macro": float(frame["detection_recall"].mean()),
        "detection_f1_macro": float(frame["detection_f1"].mean()),
        "detection_precision_micro": float(frame["detection_true_positive_iou50"].sum() / max(frame["n_foreground_predictions"].sum(), 1)),
        "detection_recall_micro": float(frame["detection_true_positive_iou50"].sum() / max(frame["n_ground_truth"].sum(), 1)),
        "average_proposals_per_image": float(frame["n_proposals"].mean()),
        "average_end_to_end_seconds_per_image": float(frame["processing_seconds"].mean()),
        "median_end_to_end_seconds_per_image": float(frame["processing_seconds"].median()),
        "candidate_matched_but_svm_error": int(frame["candidate_matched_but_svm_error"].sum()),
        "candidate_matched_but_svm_background": int(frame["candidate_matched_but_svm_background"].sum()),
        "candidate_matched_but_svm_wrong_class": int(frame["candidate_matched_but_svm_wrong_class"].sum()),
        "test_accessed": False,
        "classifier_retrained": False,
    }
    p, r = aggregate["detection_precision_micro"], aggregate["detection_recall_micro"]
    aggregate["detection_f1_micro"] = 2 * p * r / (p + r) if p + r else 0.0
    return frame, pd.DataFrame([aggregate])


def write_missed_report(misses: pd.DataFrame, summary: dict[str, Any]) -> None:
    cause_counts = summary["by_possible_primary_cause"]
    lines = [
        "# Missed Ground Truth — phân tích Candidate Generator",
        "",
        f"- Phạm vi: đúng 30 ảnh validation pilot, IoU threshold={IOU_MATCH}; không truy cập test.",
        f"- Số Ground Truth không có candidate khớp sau NMS: **{summary['missed_ground_truth_count']}**.",
        "- Các nhóm nguyên nhân dưới đây là dấu hiệu từ mask/contour/geometry/NMS, không thay thế rà soát thủ công.",
        "",
        "## Phân nhóm có bằng chứng",
        "",
    ]
    for cause, count in cause_counts.items():
        lines.append(f"- `{cause}`: {count}.")
    lines.extend([
        "",
        "Chỉ trường hợp NMS hoặc contour bị geometry filter có thể gán confidence cao nếu một box tương ứng được quan sát ở giai đoạn trước. Nhóm HSV coverage thấp, morphology/contour và trường hợp khác là giả thuyết; không tự động quy nguyên nhân chỉ dựa trên số liệu.",
        f"- GT có cạnh nhỏ hơn 16 px: {summary['small_under_16']}.",
        f"- GT thuộc ảnh có mean brightness <80: {summary['dark_image']}; ROI của biển có mean brightness <80: {summary['dark_gt_region']}.",
        f"- ROI có variance Laplacian <50 (proxy mờ, cần xem ảnh): {summary['low_blur_proxy_gt_region']}.",
        f"- Trường hợp confidence thấp/cần xem ảnh: {summary['unresolved_or_low_confidence']}.",
        "- Ảnh minh họa được lưu tại `figures/comparison/`; GT màu xanh lá, candidate matched xanh dương, candidate unmatched màu cam và được ghi chú chưa xác minh.",
        "",
        "## Định nghĩa cột",
        "",
        "- `raw_hsv_mask_max_coverage`: tỷ lệ pixel lớn nhất trong bbox GT được nhận diện bởi một trong ba mask màu trước morphology.",
        "- `best_raw_mask_contour_iou` / `best_morph_contour_iou`: IoU lớn nhất giữa bbox GT và connected contour box trước/sau morphology, chưa áp dụng geometric filter.",
        "- `best_pre_nms_candidate_iou` / `best_post_nms_candidate_iou`: IoU tốt nhất sau geometry filter, trước/sau NMS.",
        "- `possible_primary_cause` là phân loại theo bằng chứng pipeline; `possible_tags` chỉ ghi kích thước/độ sáng/độ mờ proxy.",
        "",
    ])
    (REPORT_DIR / "missed_ground_truth_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_stage5_report(
    baseline: dict[str, Any],
    experiment_results: pd.DataFrame,
    selected: dict[str, Any],
    baseline_e2e: dict[str, Any],
    selected_e2e: dict[str, Any],
    misses_summary: dict[str, Any],
) -> None:
    baseline_summary = baseline["summary"]
    experiment_lines = [
        "| Giai đoạn | Thử nghiệm | Recall macro | Precision macro | Proposals/ảnh | giây/ảnh | GT mất sau NMS |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in experiment_results.itertuples(index=False):
        lost = getattr(row, "ground_truth_lost_after_nms", "—")
        experiment_lines.append(
            f"| {row.stage} | {row.experiment} | {row.macro_candidate_recall_iou50:.4f} "
            f"| {row.macro_candidate_precision_iou50:.4f} | {row.proposals_per_image:.2f} "
            f"| {row.average_generator_seconds_per_image:.4f} | {lost} |"
        )
    selected_config_text = json.dumps({
        "config": asdict(selected["config"]),
        "thresholds": selected["thresholds"],
    }, ensure_ascii=False)
    report = f"""# Stage 5 — Tinh chỉnh Candidate Generator

## Phạm vi và giữ nguyên

- Dùng đúng 100 ảnh train pilot đã lưu để thống kê màu bbox và đúng 30 ảnh validation pilot để đánh giá.
- Không đọc test, không chạy full, không huấn luyện lại hoặc thay đổi SVM.
- Dùng nguyên annotations, seed {SEED}, IoU matching threshold {IOU_MATCH}, crop BGR gốc và Stage 4 batch preprocessing RGB 32×32 của candidate SVM.
- Kết quả chỉ là pilot trên 30 ảnh; không được diễn giải như khả năng tổng quát hóa toàn bộ dataset.

## Cấu hình baseline đã xác nhận

- HSV: red H=1–18/163–179 S≥48 V≥61; blue H=101–132 S≥49 V≥69; yellow H=10–41 S≥47 V≥53.
- Gaussian blur 3×3 trước HSV. Opening rồi closing một lần, ellipse 3×3.
- `RETR_EXTERNAL` + `CHAIN_APPROX_SIMPLE`; bbox từ `cv2.boundingRect`.
- Filter: cạnh nhỏ nhất ≥12 px; contour area ≥max(18, scale theo ảnh); aspect ratio 0,5–2,0; không có giới hạn kích thước tối đa. Solidity/circularity chỉ chấm score.
- NMS greedy, suppress khi IoU >0,45.
- Baseline đối chiếu trực tiếp 30 dòng Stage 4; số candidate và matched TP phải khớp từng ảnh.
- Mean macro recall={baseline_summary['macro_candidate_recall_iou50']:.4f}, macro precision={baseline_summary['macro_candidate_precision_iou50']:.4f}, micro recall={baseline_summary['micro_candidate_recall_iou50']:.4f}, micro precision={baseline_summary['micro_candidate_precision_iou50']:.4f}, proposals/image={baseline_summary['proposals_per_image']:.2f}, generator seconds/image={baseline_summary['average_generator_seconds_per_image']:.4f}.

## Định nghĩa metric

- Macro recall/precision: tính trên từng ảnh rồi lấy trung bình không trọng số; ảnh không có proposal có precision 0.
- Macro F1 là trung bình F1 riêng của từng ảnh, không phải harmonic mean của hai giá trị macro.
- Micro recall = tổng GT ghép một-một IoU≥0,5 / tổng GT. Micro precision = tổng match / tổng proposal.
- Proposal chưa ghép được ghi là cần rà soát; do annotation có thể chưa đầy đủ, không xem là false positive đã xác minh.
- Recall biển nhỏ dùng cạnh ngắn bbox: <16, 16–32, 32–64, ≥64 px. Nhóm sáng/tối dùng mean grayscale toàn ảnh: tối <80, bình thường 80–150, sáng ≥150.
- Ghi chú missed GT cũng đo mean grayscale và variance Laplacian trong chính bbox; ngưỡng <80 / <50 chỉ là proxy để ưu tiên rà soát, không phải chẩn đoán chắc chắn tối/mờ.
- Hỗ trợ theo kích thước baseline: <16={baseline_summary['ground_truth_size_lt16']}, 16–32={baseline_summary['ground_truth_size_16_32']}, 32–64={baseline_summary['ground_truth_size_32_64']}, ≥64={baseline_summary['ground_truth_size_ge64']}. Phân nhóm sáng: tối={baseline_summary['image_count_dark']}, bình thường={baseline_summary['image_count_normal']}, sáng={baseline_summary['image_count_bright']}; nếu nhóm rỗng thì recall để trống, không suy diễn.

## Missed Ground Truth

- GT không có candidate sau NMS: {misses_summary['missed_ground_truth_count']}.
- Nhóm bằng chứng: `{json.dumps(misses_summary['by_possible_primary_cause'], ensure_ascii=False)}`.
- Nhỏ hơn 16 px: {misses_summary['small_under_16']}; ROI tối: {misses_summary['dark_gt_region']}; ROI có proxy mờ: {misses_summary['low_blur_proxy_gt_region']}; nhóm confidence thấp: {misses_summary['unresolved_or_low_confidence']}.
- Phân tích chi tiết và ghi chú độ chắc chắn: `missed_ground_truth_analysis.md`; CSV: `missed_ground_truth.csv`.

## Experiment và lựa chọn

Mỗi experiment thay một nhóm tham số: HSV → morphology → geometry → NMS; các nhóm sau giữ nguyên thay đổi được chấp nhận ở nhóm trước. Mỗi biến thể có per-image CSV riêng trong `experiments/`; bảng tổng hợp là `experiment_results.csv`.

- Cấu hình được chọn: **{selected['name']}**.
- Luật chọn được định trước: macro recall không thấp hơn baseline, không quá 1,20× baseline proposal count, macro-F1 phải tăng; nếu không nhóm đó giữ cấu hình tích lũy trước đó. Nếu không có thay đổi thỏa điều kiện, baseline được giữ.
- Candidate counts và precision/recall trên 30 ảnh không đủ để xác nhận tổng quát hóa; cần đánh giá thêm trước khi full.
- Cấu hình đã chọn (cũng lưu trong `selected_generator_config.json`): `{selected_config_text}`.

### Kết quả từng experiment

{chr(10).join(experiment_lines)}

- NMS chỉ có thể gây miss khi GT khớp một candidate sau geometry nhưng không còn candidate khớp sau NMS; bảng trên ghi tổng trường hợp này. Thay đổi NMS chỉ nên giữ nếu có trade-off đo được.

## End-to-end với SVM Stage 4

- Baseline: candidate recall macro={baseline_e2e['candidate_recall_macro']:.4f}, detection precision/recall/F1 macro={baseline_e2e['detection_precision_macro']:.4f}/{baseline_e2e['detection_recall_macro']:.4f}/{baseline_e2e['detection_f1_macro']:.4f}, proposal/ảnh={baseline_e2e['average_proposals_per_image']:.2f}, thời gian={baseline_e2e['average_end_to_end_seconds_per_image']:.4f}s/ảnh.
- Cấu hình chọn: candidate recall macro={selected_e2e['candidate_recall_macro']:.4f}, detection precision/recall/F1 macro={selected_e2e['detection_precision_macro']:.4f}/{selected_e2e['detection_recall_macro']:.4f}/{selected_e2e['detection_f1_macro']:.4f}, proposal/ảnh={selected_e2e['average_proposals_per_image']:.2f}, thời gian={selected_e2e['average_end_to_end_seconds_per_image']:.4f}s/ảnh.
- Candidate khớp GT nhưng SVM sai/background: baseline={baseline_e2e['candidate_matched_but_svm_error']} (background={baseline_e2e['candidate_matched_but_svm_background']}, sai lớp={baseline_e2e['candidate_matched_but_svm_wrong_class']}); cấu hình chọn={selected_e2e['candidate_matched_but_svm_error']} (background={selected_e2e['candidate_matched_but_svm_background']}, sai lớp={selected_e2e['candidate_matched_but_svm_wrong_class']}). Tăng candidate recall không đồng nghĩa tăng end-to-end recall.

## Kết luận

Chưa đề xuất chạy full ngay chỉ dựa trên pilot 30 ảnh. Chỉ chuyển cấu hình sang pipeline chính sau khi xem hình mask/candidate, rà các missed GT và xác nhận trade-off candidate recall, proposal count, thời gian, cùng end-to-end detection.
"""
    (REPORT_DIR / "stage5_report.md").write_text(report, encoding="utf-8")


def run_experiments_phase(
    images: dict[str, list[str]],
    annotations: pd.DataFrame,
    thresholds: dict[str, Any],
    threshold_source: dict[str, Any],
) -> None:
    baseline = load_json(REPORT_DIR / "baseline" / "baseline_summary.json")
    if baseline.get("test_accessed") or baseline.get("images") != 30:
        raise ValueError("Baseline Stage 5 thiếu hoặc không đúng pilot validation.")
    selected = run_experiments(
        images,
        annotations,
        {"name": "baseline", "changes": [],
         "thresholds": thresholds, "config": BASELINE_CONFIG, "summary": baseline},
    )
    # Ghi trace ở cấu hình được chọn để tạo phân tích miss và hình từng giai đoạn.
    per_image, details, traces = evaluate_configuration(
        images["val"], annotations, selected["thresholds"], selected["config"],
        collect_traces=True,
    )
    trace_metrics = class_summary(per_image, details)
    missed, miss_summary = analyze_misses(
        images["val"], annotations, thresholds, BASELINE_CONFIG,
        REPORT_DIR / "missed_ground_truth.csv",
    )
    write_missed_report(missed, miss_summary)
    save_visualizations(traces, REPORT_DIR / "figures")

    models = load_models()
    selected_per_image, selected_e2e_frame = evaluate_end_to_end(
        images["val"], annotations, selected, models
    )
    selected_per_image.to_csv(
        REPORT_DIR / "detection_selected_per_image.csv", index=False, encoding="utf-8-sig"
    )
    selected_e2e = selected_e2e_frame.iloc[0].to_dict()
    baseline_choice = {"thresholds": thresholds, "config": BASELINE_CONFIG}
    _, baseline_e2e_frame = evaluate_end_to_end(images["val"], annotations, baseline_choice, models)
    baseline_e2e = baseline_e2e_frame.iloc[0].to_dict()
    detection_comparison = pd.DataFrame([
        {"configuration": "baseline", **baseline_e2e},
        {"configuration": selected["name"], **selected_e2e},
    ])
    detection_comparison.to_csv(
        REPORT_DIR / "detection_comparison.csv", index=False, encoding="utf-8-sig"
    )
    timing_comparison = pd.DataFrame([
        {
            "configuration": "baseline",
            "generator_seconds_per_image": baseline["average_generator_seconds_per_image"],
            "end_to_end_seconds_per_image": baseline_e2e["average_end_to_end_seconds_per_image"],
            "proposals_per_image": baseline["proposals_per_image"],
        },
        {
            "configuration": selected["name"],
            "generator_seconds_per_image": trace_metrics["average_generator_seconds_per_image"],
            "end_to_end_seconds_per_image": selected_e2e["average_end_to_end_seconds_per_image"],
            "proposals_per_image": trace_metrics["proposals_per_image"],
        },
    ])
    timing_comparison.to_csv(REPORT_DIR / "timing_comparison.csv", index=False, encoding="utf-8-sig")
    # Lưu baseline và config nguồn để báo cáo có thể tái lập.
    (REPORT_DIR / "source_threshold_config.yaml").write_text(
        yaml.safe_dump(threshold_source, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    write_stage5_report(
        {"summary": baseline},
        pd.read_csv(REPORT_DIR / "experiment_results.csv", encoding="utf-8-sig"),
        selected,
        baseline_e2e,
        selected_e2e,
        miss_summary,
    )


def main() -> int:
    args = parse_args()
    require_inputs()
    if args.phase == "baseline" and REPORT_DIR.exists() and any(REPORT_DIR.iterdir()):
        raise FileExistsError("reports/stage5 đã có nội dung; không ghi đè.")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(REPORT_DIR / "stage5.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    if args.phase == "baseline":
        pilot = load_pilot()
        annotations = load_annotations(pilot)
        thresholds, threshold_source = load_thresholds()
        baseline = save_baseline(pilot, annotations, thresholds, threshold_source)
        train_hsv_distribution(pilot, annotations, thresholds)
        print(json.dumps(baseline["summary"], ensure_ascii=False, indent=2))
        return 0

    if not (REPORT_DIR / "baseline" / "baseline_summary.json").is_file():
        raise RuntimeError("Chạy và xác minh baseline trước khi bắt đầu experiments.")
    pilot = load_pilot()
    annotations = load_annotations(pilot)
    thresholds, threshold_source = load_thresholds()
    run_experiments_phase(pilot, annotations, thresholds, threshold_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

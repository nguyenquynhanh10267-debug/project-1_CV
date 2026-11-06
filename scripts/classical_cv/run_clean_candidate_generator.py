"""Calibrate HSV from clean train and evaluate the frozen generator on clean val."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Initialize the package first to avoid its existing detector/image_processing import cycle.
import traditional_ml  # noqa: F401
from image_processing import find_candidates


DATASET = ROOT / "data" / "processed" / "clean_v1"
IMAGE_MANIFEST = DATASET / "metadata" / "image_manifest.csv"
ANNOTATION_MANIFEST = DATASET / "metadata" / "detection_manifest.csv"
CLASS_MAPPING = DATASET / "metadata" / "class_mapping.csv"
DATASET_METADATA = DATASET / "metadata" / "dataset_metadata.json"
OUTPUT = ROOT / "reports" / "stage6b" / "clean_v1" / "candidate_generator"
CALIBRATION_MANIFEST = OUTPUT / "calibration_manifest.csv"
HSV_DISTRIBUTION = OUTPUT / "hsv_distribution.csv"
CALIBRATION_REPORT = OUTPUT / "hsv_calibration_report.md"
THRESHOLDS_FILE = OUTPUT / "hsv_thresholds.yaml"
CONFIG_FILE = OUTPUT / "candidate_generator_config.json"
METRICS_FILE = OUTPUT / "candidate_metrics.csv"
CLASS_FILE = OUTPUT / "per_class_recall.csv"
SIZE_FILE = OUTPUT / "per_size_recall.csv"
IMAGE_FILE = OUTPUT / "per_image_results.csv"
ERROR_FILE = OUTPUT / "error_cases.csv"
EVALUATION_REPORT = OUTPUT / "candidate_generator_report.md"
VISUAL_DIR = OUTPUT / "missed_visualizations"

EXPECTED_IMAGES = {"train": 1839, "val": 355}
EXPECTED_BBOXES = {"train": 4848, "val": 805}
COLOR_PRIORS: dict[str, dict[str, Any]] = {
    "red": {"h_ranges": [[0, 12], [168, 179]], "s_min": 40},
    "yellow": {"h_ranges": [[13, 42]], "s_min": 40},
    "blue": {"h_ranges": [[90, 135]], "s_min": 40},
}
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
MAX_PIXELS_PER_BOX_COLOR = 512
GEOMETRY_CONFIG: dict[str, Any] = {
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
SIZE_GROUPS = (
    ("<16 px", 0.0, 16.0),
    ("16–31 px", 16.0, 32.0),
    (">=32 px", 32.0, math.inf),
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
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


def iou_xywh(box_a: dict[str, float], box_b: dict[str, float]) -> float:
    left = max(box_a["x"], box_b["x"])
    top = max(box_a["y"], box_b["y"])
    right = min(box_a["x"] + box_a["w"], box_b["x"] + box_b["w"])
    bottom = min(box_a["y"] + box_a["h"], box_b["y"] + box_b["h"])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = box_a["w"] * box_a["h"]
    area_b = box_b["w"] * box_b["h"]
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def broad_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    params = COLOR_PRIORS[color]
    for low, high in params["h_ranges"]:
        mask |= cv2.inRange(
            hsv,
            np.array([low, params["s_min"], 0], dtype=np.uint8),
            np.array([high, 255, 255], dtype=np.uint8),
        )
    return mask > 0


def percentile_record(values: np.ndarray, prefix: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if values.size == 0:
        return result
    quantiles = np.percentile(values.astype(np.float32), PERCENTILES)
    for percentile, value in zip(PERCENTILES, quantiles, strict=True):
        result[f"{prefix}_p{percentile:02d}"] = float(value)
    return result


def red_hue_ranges(hue: np.ndarray) -> list[list[int]]:
    unwrapped = np.where(hue > 90, hue.astype(np.int16) - 180, hue).astype(np.float32)
    low, high = np.percentile(unwrapped, [1, 99])
    low_i = int(np.floor(low))
    high_i = int(np.ceil(high))
    if low_i < 0 <= high_i:
        return [[0, min(high_i, 179)], [max(0, 180 + low_i), 179]]
    if high_i < 0:
        return [[max(0, 180 + low_i), min(179, 180 + high_i)]]
    return [[max(0, low_i), min(179, high_i)]]


def calibrate() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    required = (IMAGE_MANIFEST, ANNOTATION_MANIFEST, CLASS_MAPPING, DATASET_METADATA)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing clean dataset metadata:\n" + "\n".join(missing))

    dataset_meta = json.loads(DATASET_METADATA.read_text(encoding="utf-8"))
    if (
        dataset_meta.get("dataset_version") != "clean_v1"
        or dataset_meta.get("test_accessed") is not False
    ):
        raise ValueError("Dataset metadata does not confirm clean_v1/no-test.")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite versioned outputs: {OUTPUT}")

    images = read_rows(IMAGE_MANIFEST)
    annotations = read_rows(ANNOTATION_MANIFEST)
    mapping_rows = read_rows(CLASS_MAPPING)
    mapping = {int(row["class_id"]): row for row in mapping_rows}
    if set(mapping) != set(range(52)):
        raise ValueError("Clean class mapping must contain class IDs 0..51.")

    image_by_split = {
        split: {
            row["filename"]: row
            for row in images
            if row["split"] == split
        }
        for split in ("train", "val")
    }
    if any(len(image_by_split[split]) != EXPECTED_IMAGES[split] for split in EXPECTED_IMAGES):
        raise ValueError("Clean image manifest counts differ from expected train/val scope.")
    if any(
        row["split_original"] != "train"
        for split_rows in image_by_split.values()
        for row in split_rows.values()
    ):
        raise ValueError("Clean image manifest includes unknown/non-train provenance.")
    annotations_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        if row["split"] not in ("train", "val"):
            raise ValueError("Unexpected split in clean detection manifest.")
        if row["filename"] not in image_by_split[row["split"]]:
            raise ValueError(f"Annotation filename not in clean image manifest: {row['filename']}")
        annotations_by_image[row["filename"]].append(row)
    for split in EXPECTED_BBOXES:
        count = sum(
            len(annotations_by_image[name]) for name in image_by_split[split]
        )
        if count != EXPECTED_BBOXES[split]:
            raise ValueError(f"{split} GT count mismatch: {count}")

    samples: dict[str, dict[str, list[np.ndarray]]] = {
        color: {"h": [], "s": [], "v": []} for color in COLOR_PRIORS
    }
    calibration_rows: list[dict[str, Any]] = []
    color_boxes: Counter[tuple[int, str]] = Counter()
    bbox_samples_by_color: Counter[str] = Counter()
    class_boxes: Counter[int] = Counter()
    sample_count_by_color: Counter[str] = Counter()

    train_image_rows = image_by_split["train"]
    for filename, image_record in tqdm(
        sorted(train_image_rows.items()), desc="HSV calibration: clean train only"
    ):
        image_path = DATASET / image_record["image_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing clean train image: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise OSError(f"Cannot decode clean train image: {image_path}")
        height, width = image.shape[:2]
        if width != int(image_record["width"]) or height != int(image_record["height"]):
            raise ValueError(f"Train image size mismatch: {filename}")
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2HSV)
        for box_index, row in enumerate(annotations_by_image[filename]):
            class_id = int(row["class_id"])
            x1 = max(0, int(np.floor(float(row["xmin"]))))
            y1 = max(0, int(np.floor(float(row["ymin"]))))
            x2 = min(width, int(np.ceil(float(row["xmax"]))))
            y2 = min(height, int(np.ceil(float(row["ymax"]))))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid train GT bounds: {filename} bbox {box_index}")
            roi = hsv[y1:y2, x1:x2]
            pixels_by_color: dict[str, np.ndarray] = {}
            for color in COLOR_PRIORS:
                pixels_by_color[color] = roi[broad_mask(roi, color)]
            row_has_sample = any(len(pixels) for pixels in pixels_by_color.values())
            for color in COLOR_PRIORS:
                pixels = pixels_by_color[color]
                candidate_pixel_count = int(pixels.shape[0])
                if candidate_pixel_count:
                    if candidate_pixel_count > MAX_PIXELS_PER_BOX_COLOR:
                        indices = np.linspace(
                            0,
                            candidate_pixel_count - 1,
                            MAX_PIXELS_PER_BOX_COLOR,
                            dtype=np.int64,
                        )
                        pixels = pixels[indices]
                    samples[color]["h"].append(pixels[:, 0].copy())
                    samples[color]["s"].append(pixels[:, 1].copy())
                    samples[color]["v"].append(pixels[:, 2].copy())
                    color_boxes[(class_id, color)] += 1
                    bbox_samples_by_color[color] += 1
                    sample_count_by_color[color] += len(pixels)
                calibration_rows.append({
                    "split": "train",
                    "filename": filename,
                    "group_id": image_record["group_id"],
                    "bbox_index_in_image": box_index,
                    "class_id": class_id,
                    "class_name": mapping[class_id]["name_en"],
                    "xmin": float(row["xmin"]),
                    "ymin": float(row["ymin"]),
                    "xmax": float(row["xmax"]),
                    "ymax": float(row["ymax"]),
                    "bbox_w": float(row["bbox_w"]),
                    "bbox_h": float(row["bbox_h"]),
                    "color_group": color,
                    "broad_prior_h_ranges": json.dumps(
                        COLOR_PRIORS[color]["h_ranges"]
                    ),
                    "broad_prior_s_min": COLOR_PRIORS[color]["s_min"],
                    "candidate_pixels_before_cap": candidate_pixel_count,
                    "sampled_pixels": min(
                        candidate_pixel_count, MAX_PIXELS_PER_BOX_COLOR
                    ),
                    "sampling_rule": "evenly spaced flattened ROI indices, max 512 per bbox/color",
                    "box_has_any_color_sample": row_has_sample,
                })
            class_boxes[class_id] += 1

    distributions: list[dict[str, Any]] = []
    thresholds: dict[str, Any] = {}
    class_color_coverage: dict[str, dict[int, int]] = {}
    for color, channels in samples.items():
        if not channels["h"]:
            raise ValueError(f"No training GT pixels for color prior {color}.")
        values = {
            channel: np.concatenate(parts).astype(np.uint8)
            for channel, parts in channels.items()
        }
        if color == "red":
            h_ranges = red_hue_ranges(values["h"])
        else:
            low, high = np.percentile(values["h"], [1, 99])
            h_ranges = [[
                max(0, int(np.floor(low))),
                min(179, int(np.ceil(high))),
            ]]
        s_min = max(0, min(255, int(np.floor(np.percentile(values["s"], 10)))))
        v_min = max(0, min(255, int(np.floor(np.percentile(values["v"], 10)))))
        thresholds[color] = {
            "h_ranges": h_ranges,
            "s_min": s_min,
            "v_min": v_min,
        }
        coverage = {
            class_id: color_boxes[(class_id, color)]
            for class_id in range(52)
        }
        class_color_coverage[color] = coverage
        row: dict[str, Any] = {
            "color_group": color,
            "bbox_count_with_sample": bbox_samples_by_color[color],
            "unique_class_count_with_sample": sum(count > 0 for count in coverage.values()),
            "sampled_pixel_count": int(values["h"].size),
            "h_ranges": json.dumps(h_ranges),
            "s_min": s_min,
            "v_min": v_min,
            "hue_method": "circular 1st-99th percentiles" if color == "red" else "1st-99th percentiles",
            "s_v_method": "10th percentile of positive-prior GT pixels",
        }
        row.update(percentile_record(values["h"], "h"))
        row.update(percentile_record(values["s"], "s"))
        row.update(percentile_record(values["v"], "v"))
        distributions.append(row)

    classes_without_color = {
        color: [
            class_id for class_id in range(52)
            if class_color_coverage[color][class_id] == 0
        ]
        for color in COLOR_PRIORS
    }
    classes_without_any = [
        class_id for class_id in range(52)
        if not any(class_color_coverage[color][class_id] for color in COLOR_PRIORS)
    ]
    calibration = {
        "thresholds": thresholds,
        "method": {
            "source_split": "clean train only",
            "broad_color_priors": COLOR_PRIORS,
            "sampling": "GT bbox ROI after Gaussian 3x3 blur; broad HSV prior; max 512 deterministic evenly spaced pixels per bbox/color",
            "threshold_derivation": "Hue 1st-99th percentile (circular for red); S/V 10th percentile of candidate positive pixels",
            "validation_metadata_read_before_freeze": True,
            "validation_pixels_accessed_before_freeze": False,
            "test_accessed": False,
        },
        "source_counts": {
            "images": len(train_image_rows),
            "bounding_boxes": sum(class_boxes.values()),
            "classes": 52,
            "pixel_samples_by_color": dict(sample_count_by_color),
            "bbox_support_by_color": {
                color: sum(count > 0 for count in class_color_coverage[color].values())
                for color in COLOR_PRIORS
            },
            "classes_without_any_color_prior_pixels": classes_without_any,
            "classes_without_color_prior_pixels": classes_without_color,
        },
    }

    OUTPUT.mkdir(parents=True)
    write_rows(
        CALIBRATION_MANIFEST,
        calibration_rows,
        [
            "split", "filename", "group_id", "bbox_index_in_image", "class_id",
            "class_name", "xmin", "ymin", "xmax", "ymax", "bbox_w", "bbox_h",
            "color_group", "broad_prior_h_ranges", "broad_prior_s_min",
            "candidate_pixels_before_cap", "sampled_pixels", "sampling_rule",
            "box_has_any_color_sample",
        ],
    )
    write_rows(
        HSV_DISTRIBUTION,
        distributions,
        [
            "color_group", "bbox_count_with_sample", "unique_class_count_with_sample",
            "sampled_pixel_count", "h_ranges", "s_min", "v_min", "hue_method",
            "s_v_method",
            *[f"{channel}_p{percentile:02d}" for channel in ("h", "s", "v")
              for percentile in PERCENTILES],
        ],
    )
    with THRESHOLDS_FILE.open("w", encoding="utf-8", newline="\n") as file:
        yaml.safe_dump(
            {
                **thresholds,
                "calibration": {
                    "dataset_version": "clean_v1",
                    "source_split": "train",
                    "source_images": len(train_image_rows),
                    "source_bounding_boxes": sum(class_boxes.values()),
                    "calibration_manifest": CALIBRATION_MANIFEST.name,
                    "hsv_distribution": HSV_DISTRIBUTION.name,
                    **calibration["method"],
                },
            },
            file,
            sort_keys=False,
            allow_unicode=True,
        )
    frozen_config = {
        "dataset_version": "clean_v1",
        "thresholds_file": THRESHOLDS_FILE.name,
        "thresholds_sha256": sha256_file(THRESHOLDS_FILE),
        "calibration_manifest_sha256": sha256_file(CALIBRATION_MANIFEST),
        "hsv_distribution_sha256": sha256_file(HSV_DISTRIBUTION),
        "source_train_image_manifest_sha256": sha256_file(IMAGE_MANIFEST),
        "source_train_detection_manifest_sha256": sha256_file(ANNOTATION_MANIFEST),
        "calibration": calibration["method"],
        "geometry": GEOMETRY_CONFIG,
        "evaluation": {
            "split": "val",
            "iou_threshold": 0.5,
            "matching": "stable score-descending greedy one-to-one; class-agnostic",
            "validation_metadata_read_before_freeze": True,
            "validation_pixels_accessed_before_freeze": False,
        },
        "test_accessed": False,
    }
    CONFIG_FILE.write_text(
        json.dumps(frozen_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# Clean v1 — HSV calibration",
        "",
        "- Chỉ dùng train pixels/GT để tính ngưỡng. Validation manifest được đọc trước freeze để kiểm tra split/count; không đọc validation pixels hoặc metrics trước khi threshold/config được hash.",
        f"- Calibration set: **{len(train_image_rows)} ảnh / {sum(class_boxes.values())} GT bbox / 52 lớp**.",
        "- Mỗi GT bbox được làm blur 3×3 theo generator trước khi chuyển BGR→HSV. Pixel lấy trong chính ROI bbox; prior H/S rộng, không dùng Candidate SVM hoặc ảnh test.",
        f"- Mỗi bbox/color tối đa {MAX_PIXELS_PER_BOX_COLOR} pixel, chọn đều theo chỉ số tuyến tính để bbox lớn không chi phối. Manifest ghi pixel count trước/sau cap.",
        "- Hue priors calibration (HSV OpenCV H∈[0,179]): red [0,12]∪[168,179], yellow [13,42], blue [90,135]; S≥40. Đây là vùng lấy mẫu ban đầu, không phải threshold cuối.",
        "- Threshold H là percentile 1–99 của pixel train phù hợp (circular unwrapping cho red); S/V là percentile 10 của pixel cùng prior. Không có grid search hoặc xem validation trong lúc chọn.",
        "",
        "## Thresholds đã đóng băng",
        "",
        "| Nhóm màu | H ranges | S_min | V_min | Bbox có pixel mẫu | Pixel đã lấy mẫu |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in distributions:
        report_lines.append(
            f"| {row['color_group']} | `{row['h_ranges']}` | {row['s_min']} | "
            f"{row['v_min']} | {row['bbox_count_with_sample']} | "
            f"{row['sampled_pixel_count']} |"
        )
    report_lines.extend([
        "",
        "## Coverage và giới hạn",
        "",
        f"- Lớp không có pixel khớp bất kỳ prior màu nào: {classes_without_any or 'không có'}.",
        "- Không có pixel trong một prior màu không đồng nghĩa lớp đó không mang màu trên toàn biển; đây chỉ là coverage theo prior Hue/Saturation và ROI bbox.",
        "- Pixel trong bbox có thể chứa nền/viền ngoài biển và sampling dùng HSV priors rộng; threshold là calibration weakly supervised, không phải segmentation GT cấp pixel.",
        "- Quy tắc percentile là quyết định calibration được ghi trước khi mở validation; metrics validation dùng đúng YAML đã hash, không sửa threshold theo kết quả.",
        "- Ngưỡng file cũ không được đọc hoặc dùng.",
        "",
        "## Artifacts",
        "",
        f"- `{CALIBRATION_MANIFEST.name}`: 3 dòng mỗi bbox (một dòng/color), class/source/group, bbox, số pixel và quy tắc sampling.",
        f"- `{HSV_DISTRIBUTION.name}`: số bbox/pixel và percentile H/S/V cho mỗi color group.",
        f"- `{THRESHOLDS_FILE.name}`: ngưỡng cuối cùng cùng provenance calibration.",
        f"- `{CONFIG_FILE.name}`: geometry/evaluation config và SHA-256 để chứng minh freeze trước validation.",
        "- Test access: false; validation access before freeze: false.",
    ])
    CALIBRATION_REPORT.write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return thresholds, distributions, calibration


def load_frozen_thresholds() -> tuple[dict[str, Any], dict[str, Any]]:
    frozen = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    if frozen.get("test_accessed") is not False:
        raise ValueError("Frozen config does not confirm no-test.")
    if frozen.get("thresholds_sha256") != sha256_file(THRESHOLDS_FILE):
        raise ValueError("Frozen HSV threshold hash mismatch.")
    if frozen.get("calibration", {}).get("validation_pixels_accessed_before_freeze") is not False:
        raise ValueError("Validation pixels were read before threshold freeze.")
    loaded = yaml.safe_load(THRESHOLDS_FILE.read_text(encoding="utf-8"))
    thresholds = {
        color: loaded[color] for color in ("red", "yellow", "blue")
    }
    for color, params in thresholds.items():
        if not params.get("h_ranges") or not 0 <= int(params["s_min"]) <= 255:
            raise ValueError(f"Invalid frozen HSV threshold for {color}.")
        if not 0 <= int(params["v_min"]) <= 255:
            raise ValueError(f"Invalid frozen HSV value floor for {color}.")
    return thresholds, frozen


def greedy_match(
    proposals: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
) -> tuple[dict[int, int], dict[int, int]]:
    candidate_to_gt: dict[int, int] = {}
    matched_gt: dict[int, int] = {}
    order = sorted(range(len(proposals)), key=lambda index: proposals[index]["score"], reverse=True)
    for candidate_index in order:
        choices = [
            (iou_xywh(proposals[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in matched_gt
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= 0.5:
            candidate_to_gt[candidate_index] = gt_index
            matched_gt[gt_index] = candidate_index
    return candidate_to_gt, matched_gt


def box_from_annotation(row: dict[str, str]) -> dict[str, float]:
    xmin = float(row["xmin"])
    ymin = float(row["ymin"])
    xmax = float(row["xmax"])
    ymax = float(row["ymax"])
    return {
        "x": xmin,
        "y": ymin,
        "w": xmax - xmin,
        "h": ymax - ymin,
        "class_id": int(row["class_id"]),
    }


def size_group(box: dict[str, float]) -> str:
    short_edge = min(box["w"], box["h"])
    for name, low, high in SIZE_GROUPS:
        if low <= short_edge < high:
            return name
    raise ValueError(f"Unexpected bbox short edge: {short_edge}")


def render_missed_image(
    image: np.ndarray,
    filename: str,
    missed: list[tuple[int, dict[str, float], dict[str, str], float, int | None]],
    proposals: list[dict[str, Any]],
    destination: Path,
) -> None:
    canvas = image.copy()
    cv2.putText(
        canvas, f"Missed GT: {filename} | count={len(missed)}",
        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
        cv2.LINE_AA,
    )
    for proposal in proposals[:30]:
        x, y = int(proposal["x"]), int(proposal["y"])
        w, h = int(proposal["w"]), int(proposal["h"])
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 200, 0), 1)
    for gt_index, box, row, best_iou, _ in missed:
        x1, y1 = int(round(box["x"])), int(round(box["y"]))
        x2 = int(round(box["x"] + box["w"]))
        y2 = int(round(box["y"] + box["h"]))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"GT{gt_index} c{row['class_id']} {box['w']:.0f}x{box['h']:.0f} IoU={best_iou:.2f}"
        cv2.putText(
            canvas, label[:70], (x1, max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), canvas):
        raise OSError(f"Could not write missed-case visualization: {destination}")


def evaluate(thresholds: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    image_rows = read_rows(IMAGE_MANIFEST)
    annotations = read_rows(ANNOTATION_MANIFEST)
    mapping_rows = read_rows(CLASS_MAPPING)
    if any(row["split"] == "test" for row in image_rows + annotations):
        raise ValueError("Clean manifests unexpectedly include a test split.")
    val_images = {
        row["filename"]: row for row in image_rows if row["split"] == "val"
    }
    if len(val_images) != EXPECTED_IMAGES["val"] or any(
        row["split_original"] != "train" for row in val_images.values()
    ):
        raise ValueError("Validation manifest is not the expected clean allowlist.")
    gt_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        if row["split"] == "val":
            gt_by_image[row["filename"]].append(row)
    if sum(map(len, gt_by_image.values())) != EXPECTED_BBOXES["val"]:
        raise ValueError("Clean validation GT count mismatch.")
    if any(not gt_by_image[name] for name in val_images):
        raise ValueError("A clean validation image has no GT; report explicitly before continuing.")

    # This is the first point at which validation pixels are read; frozen hashes were verified above.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    class_names = {int(row["class_id"]): row["name_vi"] for row in mapping_rows}
    per_image: list[dict[str, Any]] = []
    per_class_counts: dict[int, Counter[str]] = {
        class_id: Counter() for class_id in range(52)
    }
    per_size_counts: dict[str, Counter[str]] = {
        name: Counter() for name, _, _ in SIZE_GROUPS
    }
    error_rows: list[dict[str, Any]] = []
    runtime_values: list[float] = []
    total_gt = 0
    total_matched = 0
    total_proposals = 0
    visual_count = 0

    for filename in tqdm(sorted(val_images), desc="Candidate Generator: clean val"):
        image_record = val_images[filename]
        image_path = DATASET / image_record["image_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise OSError(f"Cannot decode clean validation image: {image_path}")
        gt_rows = gt_by_image[filename]
        gt_boxes = [box_from_annotation(row) for row in gt_rows]

        start = time.perf_counter()
        proposals = find_candidates(
            image,
            thresholds,
            min_side=12,
            nms_iou_threshold=0.45,
            morphology_mode="open_close",
            kernel_size=3,
            morphology_iterations=1,
            min_contour_area=18.0,
            aspect_ratio_min=0.5,
            aspect_ratio_max=2.0,
            max_side_fraction=None,
        )
        elapsed = time.perf_counter() - start
        runtime_values.append(elapsed)
        candidate_to_gt, matched_gt = greedy_match(proposals, gt_boxes)
        tp = len(matched_gt)
        gt_count = len(gt_boxes)
        proposal_count = len(proposals)
        recall = tp / gt_count
        precision = tp / proposal_count if proposal_count else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        per_image.append({
            "filename": filename,
            "group_id": image_record["group_id"],
            "ground_truth": gt_count,
            "proposals": proposal_count,
            "matched_gt": tp,
            "missed_gt": gt_count - tp,
            "candidate_recall": recall,
            "candidate_precision": precision,
            "candidate_f1": f1,
            "generator_runtime_seconds": elapsed,
            "proposals_per_second": proposal_count / elapsed if elapsed > 0 else 0.0,
        })
        total_gt += gt_count
        total_matched += tp
        total_proposals += proposal_count

        for gt_index, row in enumerate(gt_rows):
            class_id = int(row["class_id"])
            box = gt_boxes[gt_index]
            group = size_group(box)
            per_class_counts[class_id]["ground_truth"] += 1
            per_size_counts[group]["ground_truth"] += 1
            candidate_index = matched_gt.get(gt_index)
            if candidate_index is not None:
                per_class_counts[class_id]["matched"] += 1
                per_size_counts[group]["matched"] += 1
                continue
            best_index: int | None = None
            best_iou = 0.0
            for proposal_index, proposal in enumerate(proposals):
                overlap = iou_xywh(proposal, box)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = proposal_index
            reason = (
                "candidate_conflict_after_greedy_assignment"
                if best_iou >= 0.5
                else "no_candidate_iou_at_least_0.5"
            )
            error_rows.append({
                "filename": filename,
                "gt_index": gt_index,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "xmin": row["xmin"],
                "ymin": row["ymin"],
                "xmax": row["xmax"],
                "ymax": row["ymax"],
                "bbox_w": row["bbox_w"],
                "bbox_h": row["bbox_h"],
                "short_edge_px": min(box["w"], box["h"]),
                "size_group": group,
                "best_candidate_index": best_index,
                "best_candidate_iou": best_iou,
                "best_candidate_x": proposals[best_index]["x"] if best_index is not None else "",
                "best_candidate_y": proposals[best_index]["y"] if best_index is not None else "",
                "best_candidate_w": proposals[best_index]["w"] if best_index is not None else "",
                "best_candidate_h": proposals[best_index]["h"] if best_index is not None else "",
                "reason": reason,
            })

        missed_for_image = [
            (
                gt_index,
                gt_boxes[gt_index],
                gt_rows[gt_index],
                float(next(
                    row["best_candidate_iou"] for row in error_rows[::-1]
                    if row["filename"] == filename and int(row["gt_index"]) == gt_index
                )),
                None,
            )
            for gt_index in range(gt_count)
            if gt_index not in matched_gt
        ]
        if missed_for_image:
            visual_path = VISUAL_DIR / f"{Path(filename).stem}_missed.png"
            render_missed_image(
                image, filename, missed_for_image, proposals, visual_path
            )
            visual_count += 1

    mean_recall = float(np.mean([row["candidate_recall"] for row in per_image]))
    mean_precision = float(np.mean([row["candidate_precision"] for row in per_image]))
    mean_f1 = float(np.mean([row["candidate_f1"] for row in per_image]))
    micro_recall = total_matched / total_gt if total_gt else 0.0
    micro_precision = total_matched / total_proposals if total_proposals else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )
    summary = {
        "dataset_version": "clean_v1",
        "split": "val",
        "images": len(per_image),
        "ground_truth_boxes": total_gt,
        "candidate_proposals": total_proposals,
        "matched_gt": total_matched,
        "missed_gt": total_gt - total_matched,
        "candidate_recall_macro_per_image": mean_recall,
        "candidate_recall_micro": micro_recall,
        "candidate_precision_macro_per_image": mean_precision,
        "candidate_precision_micro": micro_precision,
        "candidate_f1_macro_per_image": mean_f1,
        "candidate_f1_micro": micro_f1,
        "average_proposals_per_image": total_proposals / len(per_image),
        "runtime_mean_seconds_per_image": float(np.mean(runtime_values)),
        "runtime_median_seconds_per_image": float(np.median(runtime_values)),
        "runtime_p95_seconds_per_image": float(np.percentile(runtime_values, 95)),
        "test_accessed": False,
        "unknown_images_used": False,
        "candidate_svm_used": False,
        "training_performed": False,
        "hpo_performed": False,
        "thresholds_sha256": frozen["thresholds_sha256"],
    }

    class_rows = []
    for class_id in range(52):
        gt_count = per_class_counts[class_id]["ground_truth"]
        matched = per_class_counts[class_id]["matched"]
        class_rows.append({
            "class_id": class_id,
            "class_name": class_names[class_id],
            "ground_truth": gt_count,
            "matched_gt": matched,
            "missed_gt": gt_count - matched,
            "recall": matched / gt_count if gt_count else "N/A",
        })
    size_rows = []
    for name, low, high in SIZE_GROUPS:
        gt_count = per_size_counts[name]["ground_truth"]
        matched = per_size_counts[name]["matched"]
        size_rows.append({
            "size_group": name,
            "min_short_edge_px": low,
            "max_short_edge_exclusive_px": high if math.isfinite(high) else "unbounded",
            "ground_truth": gt_count,
            "matched_gt": matched,
            "missed_gt": gt_count - matched,
            "recall": matched / gt_count if gt_count else "N/A",
        })
    calibration_metadata = yaml.safe_load(
        THRESHOLDS_FILE.read_text(encoding="utf-8")
    )["calibration"]
    distribution_rows = read_rows(HSV_DISTRIBUTION)

    write_rows(
        METRICS_FILE, [summary], list(summary),
    )
    write_rows(
        CLASS_FILE, class_rows,
        ["class_id", "class_name", "ground_truth", "matched_gt", "missed_gt", "recall"],
    )
    write_rows(
        SIZE_FILE, size_rows,
        ["size_group", "min_short_edge_px", "max_short_edge_exclusive_px",
         "ground_truth", "matched_gt", "missed_gt", "recall"],
    )
    write_rows(
        IMAGE_FILE, per_image,
        ["filename", "group_id", "ground_truth", "proposals", "matched_gt",
         "missed_gt", "candidate_recall", "candidate_precision", "candidate_f1",
         "generator_runtime_seconds", "proposals_per_second"],
    )
    write_rows(
        ERROR_FILE, error_rows,
        ["filename", "gt_index", "class_id", "class_name", "xmin", "ymin",
         "xmax", "ymax", "bbox_w", "bbox_h", "short_edge_px", "size_group",
         "best_candidate_index", "best_candidate_iou", "best_candidate_x",
         "best_candidate_y", "best_candidate_w", "best_candidate_h", "reason"],
    )

    report_lines = [
        "# Candidate Generator — clean_v1 validation",
        "",
        "- Candidate Generator hiện có được tái sử dụng nguyên trạng; không dùng SVM/background gate.",
        "- HSV thresholds được calibrate từ clean train, lưu và SHA-256 khóa trước lần đọc validation đầu tiên.",
        "- Validation: 355 ảnh / 805 GT; IoU≥0,5, stable score-descending greedy one-to-one, class-agnostic.",
        "- Precision = matched candidate / proposals; recall = matched GT / GT; F1 là harmonic mean. Macro = trung bình per-image; micro = aggregate counts.",
        "- Candidate chưa matched không được mặc định diễn giải là false positive đã xác minh.",
        "",
        "## HSV calibration (clean train only)",
        "",
        f"- Nguồn calibration: **{calibration_metadata['source_images']} ảnh, {calibration_metadata['source_bounding_boxes']} bbox**; số pixel được lấy mẫu theo màu nằm trong bảng dưới.",
        "- Hue range được ước lượng theo percentile 1–99 (circular cho đỏ); S_min/V_min theo percentile 10. Cấu hình trong YAML đã được freeze trước validation.",
        "",
        "| Màu | H ranges | S_min | V_min | Bbox có mẫu | Pixel mẫu |",
        "|---|---|---:|---:|---:|---:|",
        *[
            f"| {row['color_group']} | `{row['h_ranges']}` | {row['s_min']} | "
            f"{row['v_min']} | {row['bbox_count_with_sample']} | "
            f"{row['sampled_pixel_count']} |"
            for row in distribution_rows
        ],
        "",
        "## Tổng thể",
        "",
        "| Ảnh | GT | Proposals | Matched | Missed | Recall macro | Recall micro | Precision macro/micro | F1 macro/micro | Proposals/ảnh | Runtime mean/ảnh (s) | Runtime p95 (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {summary['images']} | {total_gt} | {total_proposals} | {total_matched} | {total_gt-total_matched} | {mean_recall:.4f} | {micro_recall:.4f} | {mean_precision:.4f}/{micro_precision:.4f} | {mean_f1:.4f}/{micro_f1:.4f} | {summary['average_proposals_per_image']:.2f} | {summary['runtime_mean_seconds_per_image']:.4f} | {summary['runtime_p95_seconds_per_image']:.4f} |",
        "",
        "## Recall theo kích thước cạnh ngắn",
        "",
        "| Nhóm | GT | Matched | Missed | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in size_rows:
        report_lines.append(
            f"| {row['size_group']} | {row['ground_truth']} | {row['matched_gt']} | "
            f"{row['missed_gt']} | {row['recall']} |"
        )
    report_lines.extend([
        "",
        "## Recall theo class",
        "",
        "Chi tiết đủ 52 lớp nằm trong `per_class_recall.csv`; lớp không có validation GT có recall `N/A`.",
        "",
        "## Misses",
        "",
        f"- Missed GT: **{len(error_rows)}**; các nguyên nhân ghi trong CSV là chẩn đoán hình học theo matching, không phải xác nhận lỗi nhãn.",
        f"- Ảnh visualization được lưu: **{visual_count}** trong `missed_visualizations/` (đỏ=GT bị bỏ sót, xanh=candidate).",
        "- Nếu best candidate IoU≥0,5 nhưng GT vẫn unmatched, ghi `candidate_conflict_after_greedy_assignment`; nếu không, `no_candidate_iou_at_least_0.5`.",
        "",
        "## Kết luận/giới hạn",
        "",
        "- Đây là baseline hình học/màu không phân lớp; candidate recall cần đủ trước khi thêm background gate/classifier.",
        "- Validation chỉ chứa GT của 43/52 lớp; 9 lớp còn lại không thể có recall validation có ý nghĩa.",
        "- Nhóm <16 px có ít mẫu; kết quả nhóm này cần được cân nhắc cùng support và từng miss.",
        "- Threshold đã freeze trước validation; mọi thay đổi sau khi xem kết quả sẽ là tuning và cần được ghi nhận riêng.",
        "- Không truy cập test/unknown; không training, HPO hoặc sử dụng Candidate SVM Stage 4.",
        "",
        "## Sẵn sàng chuyển sang huấn luyện SVM?",
        "",
        f"- **Chưa đủ cho pipeline end-to-end**: candidate chỉ khớp {total_matched}/{total_gt} GT (micro recall {micro_recall:.1%}); SVM không thể phân loại {total_gt-total_matched} GT mà generator chưa đề xuất.",
        f"- Nhóm cạnh ngắn <16 px chỉ đạt {size_rows[0]['recall']:.1%} recall ({size_rows[0]['matched_gt']}/{size_rows[0]['ground_truth']}); đây là điểm yếu rõ rệt cần được xử lý trước khi kỳ vọng detection tốt.",
        "- Đây không phải ngưỡng pass/fail đã định trước; kết luận dựa trên số liệu thực nghiệm và giới hạn không thể khôi phục proposal bị bỏ sót. Có thể huấn luyện classifier riêng trên crop, nhưng chưa nên coi candidate pipeline này là đầu vào detection đủ tin cậy.",
        "",
        "## Reproducibility",
        "",
        f"- Frozen config: `{CONFIG_FILE.name}`; thresholds SHA-256: `{frozen['thresholds_sha256']}`.",
        f"- Generator source SHA-256: `{sha256_file(ROOT / 'src' / 'image_processing.py')}`.",
        "- Hình học: blur 3×3, open/close ellipse 3×3 ×1, min side 12, contour area 18, aspect 0,5–2,0, no max side, NMS IoU 0,45.",
    ])
    EVALUATION_REPORT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary["visualizations_saved"] = visual_count
    return summary


def main() -> None:
    started = time.perf_counter()
    thresholds, distributions, calibration = calibrate()
    frozen_thresholds, frozen = load_frozen_thresholds()
    if frozen_thresholds != thresholds:
        raise ValueError("Thresholds changed after calibration freeze.")
    summary = evaluate(frozen_thresholds, frozen)
    summary["calibration_images"] = calibration["source_counts"]["images"]
    summary["calibration_bounding_boxes"] = calibration["source_counts"]["bounding_boxes"]
    summary["calibration_pixel_samples"] = calibration["source_counts"]["pixel_samples_by_color"]
    summary["thresholds"] = frozen_thresholds
    summary["elapsed_total_seconds"] = time.perf_counter() - started
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Audit trực quan Stage 6 từ artifact đã lưu, không chạy lại inference."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import run_image_processing as pipeline

STAGE6 = ROOT / "reports" / "stage6"
RUN = STAGE6 / "inference_20261105_195351"
AUDIT = STAGE6 / f"analysis_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
REPORT = AUDIT / "stage6_report.md"
OUTPUTS = (
    AUDIT / "missed_gt_visual_audit.csv",
    AUDIT / "svm_error_analysis.csv",
    AUDIT / "detection_comparison.csv",
    AUDIT / "size_group_comparison.csv",
)
IMAGE_DIR = ROOT / "data" / "processed" / "detection" / "images" / "val"
VIS = AUDIT / "visualizations"
CLASS_MAPPING_FILE = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"


def require_clean_destinations() -> None:
    existing = [str(path) for path in (AUDIT, REPORT, *OUTPUTS) if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite Stage 6 audit outputs:\n" + "\n".join(existing))
    for folder in (
        "overview", "missed_gt", "small_signs", "svm_errors",
        "unmatched_foreground",
    ):
        path = VIS / folder
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty visualization folder: {path}")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def iou(box_a: dict[str, Any], box_b: dict[str, Any]) -> float:
    return pipeline.iou_xywh(box_a, box_b)


def to_boxes(rows: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "x": float(row.xmin),
            "y": float(row.ymin),
            "w": float(row.xmax) - float(row.xmin),
            "h": float(row.ymax) - float(row.ymin),
            "class_id": int(row.class_id),
        }
        for row in rows.itertuples(index=False)
    ]


def match_gt(
    candidates: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> set[int]:
    matched: set[int] = set()
    for candidate in sorted(candidates, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        overlaps = [
            (iou(candidate, gt), index)
            for index, gt in enumerate(ground_truth)
            if index not in matched
        ]
        best_iou, gt_index = max(overlaps, default=(0.0, -1))
        if best_iou >= 0.5:
            matched.add(gt_index)
    return matched


def row_boxes(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "x": float(row.x),
            "y": float(row.y),
            "w": float(row.w),
            "h": float(row.h),
            "score": float(row.score),
            "color": str(row.color),
        }
        for row in frame.itertuples(index=False)
    ]


def clipped_roi(box: dict[str, Any], shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    x1 = max(0, int(math.floor(float(box["x"]))))
    y1 = max(0, int(math.floor(float(box["y"]))))
    x2 = min(shape[1], int(math.ceil(float(box["x"]) + float(box["w"]))))
    y2 = min(shape[0], int(math.ceil(float(box["y"]) + float(box["h"]))))
    return x1, y1, x2, y2


def mask_coverage(mask: np.ndarray, box: dict[str, Any]) -> float:
    x1, y1, x2, y2 = clipped_roi(box, mask.shape)
    roi = mask[y1:y2, x1:x2]
    return float(np.count_nonzero(roi) / roi.size) if roi.size else 0.0


def component_boxes(mask: np.ndarray, color: str) -> list[dict[str, Any]]:
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        hull = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = area / hull if hull else 0.0
        circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
        boxes.append({
            "x": x, "y": y, "w": w, "h": h, "color": color,
            "score": 0.5 * solidity + 0.5 * min(circularity, 1.0),
        })
    return boxes


def max_iou(box: dict[str, Any], others: list[dict[str, Any]]) -> float:
    return max((iou(box, other) for other in others), default=0.0)


def draw_box(
    image: np.ndarray,
    box: dict[str, Any],
    color: tuple[int, int, int],
    label: str = "",
    scale: float = 1.0,
    offset_x: int = 0,
    offset_y: int = 0,
) -> None:
    x = offset_x + int(round(float(box["x"]) * scale))
    y = offset_y + int(round(float(box["y"]) * scale))
    w, h = max(1, int(round(float(box["w"]) * scale))), max(1, int(round(float(box["h"]) * scale)))
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    if label:
        cv2.putText(image, label[:24], (x, max(14, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def fit_image(image: np.ndarray, width: int, height: int, nearest: bool = False) -> tuple[np.ndarray, float]:
    scale = min(width / max(1, image.shape[1]), height / max(1, image.shape[0]))
    resized = cv2.resize(
        image,
        (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
        interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA,
    )
    return resized, scale


def panel(
    source: np.ndarray,
    title: str,
    ground_truth: list[dict[str, Any]],
    candidates: pd.DataFrame | None = None,
    errors: pd.DataFrame | None = None,
    candidate_color: tuple[int, int, int] = (255, 0, 0),
    draw_gt: bool = True,
    unmatched_gt_indices: set[int] | None = None,
) -> np.ndarray:
    width, height = 560, 330
    fitted, scale = fit_image(source, width, height - 34)
    result = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.putText(result, title[:90], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1)
    ox = (width - fitted.shape[1]) // 2
    oy = 34
    result[oy:oy + fitted.shape[0], ox:ox + fitted.shape[1]] = fitted
    if draw_gt:
        for index, gt in enumerate(ground_truth):
            gt_color = (0, 0, 160) if unmatched_gt_indices and index in unmatched_gt_indices else (0, 255, 0)
            draw_box(result, gt, gt_color, f"GT{index}:{gt['class_id']}", scale, ox, oy)
    if candidates is not None:
        for row in candidates.itertuples(index=False):
            color = candidate_color
            label = ""
            if errors is not None:
                status = str(row.candidate_status)
                if pd.notna(row.predicted_class_id) and int(row.predicted_class_id) == 52:
                    color, label = (255, 0, 255), "BG"
                elif status == "matched_wrong_class":
                    color, label = (0, 0, 255), f"WRONG:{int(row.predicted_class_id)}"
                elif status == "matched_correct_class":
                    color, label = (0, 150, 0), f"CLASS:{int(row.predicted_class_id)}"
                else:
                    color, label = (0, 165, 255), f"UNVERIFIED:{int(row.predicted_class_id)}"
            draw_box(result, row._asdict(), color, label, scale, ox, oy)
    return result


def save_overviews(
    images: list[str],
    annotations: pd.DataFrame,
    candidates: dict[str, pd.DataFrame],
    detections: dict[str, pd.DataFrame],
    per_image: dict[str, pd.DataFrame],
) -> int:
    out = VIS / "overview"
    out.mkdir(parents=True, exist_ok=True)
    for filename in images:
        image = cv2.imread(str(IMAGE_DIR / filename), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot read validation image {filename}")
        gt = to_boxes(annotations[annotations.filename == filename])
        panels = [panel(image, f"Original + GT ({len(gt)})", gt)]
        for config, color in (("baseline", (255, 0, 0)), ("experimental", (0, 165, 255))):
            rows = candidates[config]
            rows = rows[rows.filename == filename]
            info = per_image[config].loc[filename]
            candidate_matched_gt = set(
                pd.to_numeric(rows.matched_gt_index, errors="coerce").dropna().astype(int).tolist()
            )
            panels.append(panel(
                image, f"{config}: candidates {int(info.n_candidates_after_nms)}, matched {int(info.candidate_matched_tp_iou50)}",
                gt, rows, candidate_color=color,
                unmatched_gt_indices=set(range(len(gt))) - candidate_matched_gt,
            ))
            det_tp = detections[config]
            det_tp = det_tp[(det_tp.filename == filename) & (det_tp.detection_true_positive.astype(bool))]
            detected_gt = set(
                pd.to_numeric(det_tp.detection_matched_gt_index, errors="coerce").dropna().astype(int).tolist()
            )
            panels.append(panel(
                image,
                f"{config}: detections {int(info.n_detection_tp_iou50)} TP, "
                f"{int(info.n_matched_wrong_class)} wrong, {int(info.n_matched_background)} BG",
                gt, rows, errors=rows, candidate_color=color,
                unmatched_gt_indices=set(range(len(gt))) - detected_gt,
            ))
        summary = np.full((330, 560, 3), 24, dtype=np.uint8)
        cv2.putText(summary, filename, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 1)
        for row, config in enumerate(("baseline", "experimental")):
            info = per_image[config].loc[filename]
            text = (
                f"{config}: GT={len(gt)}, candidate={int(info.n_candidates_after_nms)}, "
                f"candidate TP={int(info.candidate_matched_tp_iou50)}"
            )
            cv2.putText(summary, text, (12, 110 + row * 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1)
            text = (
                f"detection TP={int(info.n_detection_tp_iou50)}, wrong={int(info.n_matched_wrong_class)}, "
                f"background={int(info.n_matched_background)}"
            )
            cv2.putText(summary, text, (12, 140 + row * 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1)
        panels.append(summary)
        grid = np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))
        path = out / f"{Path(filename).stem}.jpg"
        if not cv2.imwrite(str(path), grid):
            raise OSError(f"Could not write overview {path}")
    return len(images)


def audit_missed(
    missed_gt: pd.DataFrame,
    annotations: pd.DataFrame,
    contour_tables: dict[str, pd.DataFrame],
    geometry: dict[str, pd.DataFrame],
    candidates: dict[str, pd.DataFrame],
    trace_root: Path,
) -> tuple[pd.DataFrame, int]:
    rows = []
    visual_dir = VIS / "missed_gt"
    visual_dir.mkdir(parents=True, exist_ok=True)
    for record in missed_gt[~missed_gt.matched_baseline.astype(bool)].itertuples(index=False):
        filename = str(record.filename)
        gt_index = int(record.gt_index)
        gt = {
            "x": float(record.x), "y": float(record.y),
            "w": float(record.w), "h": float(record.h),
            "class_id": int(record.class_id),
        }
        image = cv2.imread(str(IMAGE_DIR / filename), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot read validation image {filename}")
        masks = {}
        for config in ("baseline", "experimental"):
            masks[config] = {}
            for color in ("red", "blue", "yellow"):
                for stage in ("raw", "morph"):
                    path = trace_root / config / "masks" / f"{Path(filename).stem}_{color}_{stage}.png"
                    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        raise FileNotFoundError(f"Missing saved mask trace: {path}")
                    masks[config][f"{color}_{stage}"] = mask

        raw_boxes = {
            config: [
                box
                for color in ("red", "blue", "yellow")
                for box in component_boxes(masks[config][f"{color}_raw"], color)
            ]
            for config in ("baseline", "experimental")
        }
        contour_iou: dict[str, dict[str, float]] = {}
        for config in ("baseline", "experimental"):
            frame = contour_tables[config]
            frame = frame[frame.filename == filename]
            contour_iou[config] = {
                "morph": max_iou(gt, row_boxes(frame)),
                "rejected": max_iou(gt, row_boxes(frame[~frame.passed_geometry.astype(bool)])),
                "accepted": max_iou(gt, row_boxes(frame[frame.passed_geometry.astype(bool)])),
                "raw": max_iou(gt, raw_boxes[config]),
            }

        geometry_by_config = {}
        for config in ("baseline", "experimental"):
            frame = geometry[config]
            geometry_by_config[config] = frame[frame.filename == filename]
        base_pre = row_boxes(geometry_by_config["baseline"])
        exp_pre = row_boxes(geometry_by_config["experimental"])
        base_post_frame = candidates["baseline"]
        base_post_frame = base_post_frame[base_post_frame.filename == filename]
        exp_post_frame = candidates["experimental"]
        exp_post_frame = exp_post_frame[exp_post_frame.filename == filename]
        base_post = row_boxes(base_post_frame)
        exp_post = row_boxes(exp_post_frame)

        base_pre_matched = match_gt(base_pre, to_boxes(annotations[annotations.filename == filename]))
        gt_rows = to_boxes(annotations[annotations.filename == filename])
        base_post_matched = match_gt(base_post, gt_rows)
        stage5_matched = match_gt(exp_post, gt_rows)
        raw_cov = max(
            (mask_coverage(masks["baseline"][f"{color}_raw"], gt) for color in ("red", "blue", "yellow")),
            default=0.0,
        )
        morph_cov = max(
            (mask_coverage(masks["baseline"][f"{color}_morph"], gt) for color in ("red", "blue", "yellow")),
            default=0.0,
        )
        nearby_raw_count = sum(
            iou(box, gt) > 0.05 for box in raw_boxes["baseline"]
        )
        pre_iou = max_iou(gt, base_pre)
        post_iou = max_iou(gt, base_post)
        exp_iou = max_iou(gt, exp_post)

        evidence = [
            "baseline_raw_hsv_masks", "baseline_morph_masks",
            "baseline_raw_mask_components_derived_from_saved_masks",
            "baseline_post_morph_contour_table", "baseline_pre_nms_geometry_candidates",
            "baseline_post_nms_candidates", "experimental_raw_and_morph_masks",
            "experimental_post_morph_contour_table", "experimental_candidates",
        ]
        if record.gt_index in base_pre_matched and record.gt_index not in base_post_matched:
            cause = "nms"
            confidence = "high"
            notes = "GT is matched by the pre-NMS geometry candidates under the saved score-ordered matcher, but not after NMS."
        elif contour_iou["baseline"]["rejected"] >= 0.5:
            rejected = contour_tables["baseline"]
            rejected = rejected[
                (rejected.filename == filename)
                & (~rejected.passed_geometry.astype(bool))
            ].copy()
            rejected["gt_iou"] = rejected.apply(lambda row: iou(gt, row._asdict()), axis=1)
            rejected = rejected[rejected.gt_iou >= 0.5]
            reasons = sorted(set(rejected.reject_reason.astype(str)))
            cause = "geometry"
            confidence = "high"
            notes = "A saved post-morph contour bbox reaches IoU >= 0.5 but is rejected by geometry: " + ",".join(reasons)
        elif contour_iou["baseline"]["raw"] >= 0.5 and contour_iou["baseline"]["morph"] < 0.5:
            cause = "morphology"
            confidence = "supported_hypothesis"
            notes = "A connected component from saved raw HSV masks overlaps GT at IoU >= 0.5; no post-morph contour bbox does."
        elif raw_cov < 0.15:
            cause = "hsv"
            confidence = "supported_hypothesis"
            notes = f"Maximum raw HSV mask coverage inside GT is {raw_cov:.3f} (<0.15); this is evidence of weak mask coverage, not proof the color threshold is the sole cause."
        elif raw_cov >= 0.15 and nearby_raw_count >= 2 and contour_iou["baseline"]["raw"] < 0.5:
            cause = "contour_fragmentation"
            confidence = "supported_hypothesis"
            notes = f"Raw mask covers {raw_cov:.3f} of GT and at least two raw-mask components overlap the ROI, but none has a GT-aligned bbox."
        else:
            cause = "insufficient_evidence"
            confidence = "unknown"
            notes = "Saved mask/contour/candidate evidence does not isolate a single failing stage."

        rows.append({
            "image_id": filename,
            "gt_id": gt_index,
            "class_id": gt["class_id"],
            "bbox_width": gt["w"],
            "bbox_height": gt["h"],
            "nearest_candidate_iou_baseline": post_iou,
            "nearest_candidate_iou_stage5": exp_iou,
            "recovered_by_stage5": record.gt_index in stage5_matched,
            "suspected_failure_stage": cause,
            "evidence_available": ";".join(evidence),
            "confidence_of_diagnosis": confidence,
            "notes": notes,
            "raw_hsv_mask_max_coverage": raw_cov,
            "morph_mask_max_coverage": morph_cov,
            "nearest_raw_mask_component_iou": contour_iou["baseline"]["raw"],
            "nearest_morph_contour_iou": contour_iou["baseline"]["morph"],
            "nearest_geometry_candidate_iou_pre_nms": pre_iou,
            "nearest_rejected_contour_iou": contour_iou["baseline"]["rejected"],
            "nearest_geometry_candidate_iou_post_nms": post_iou,
            "nearest_stage5_post_nms_iou": exp_iou,
        })
        save_missed_visual(
            filename, gt_index, gt, image, masks,
            raw_boxes, contour_tables, geometry_by_config,
            candidates, cause, visual_dir / f"{Path(filename).stem}_gt{gt_index:02d}.jpg",
        )
    return pd.DataFrame(rows), len(rows)


def save_missed_visual(
    filename: str,
    gt_index: int,
    gt: dict[str, Any],
    image: np.ndarray,
    masks: dict[str, dict[str, np.ndarray]],
    raw_boxes: dict[str, list[dict[str, Any]]],
    contour_tables: dict[str, pd.DataFrame],
    geometry: dict[str, pd.DataFrame],
    candidates: dict[str, pd.DataFrame],
    cause: str,
    destination: Path,
) -> None:
    x1, y1, x2, y2 = clipped_roi(gt, image.shape)
    roi = image[y1:y2, x1:x2]
    scale = max(2, min(12, 240 // max(1, roi.shape[0]), 240 // max(1, roi.shape[1])))
    enlarged = cv2.resize(roi, (max(1, roi.shape[1] * scale), max(1, roi.shape[0] * scale)), interpolation=cv2.INTER_NEAREST)
    annotated = image.copy()
    draw_box(annotated, gt, (0, 0, 255), f"GT{gt_index}", 1.0)

    panels = []
    for config in ("baseline", "experimental"):
        comp = annotated.copy()
        frame = candidates[config]
        frame = frame[frame.filename == filename]
        if not frame.empty:
            closest = max(frame.itertuples(index=False), key=lambda row: iou(gt, row._asdict()))
            if iou(gt, closest._asdict()) > 0:
                draw_box(comp, closest._asdict(), (255, 0, 0) if config == "baseline" else (0, 165, 255), f"IoU {iou(gt, closest._asdict()):.2f}")
        panels.append((f"{config} nearest candidate over GT", comp))
        raw_contour_image = annotated.copy()
        for box in raw_boxes[config]:
            if iou(box, gt) > 0:
                draw_box(raw_contour_image, box, (0, 220, 220), "raw component")
        panels.append((f"{config} raw-mask components", raw_contour_image))
        contour_image = annotated.copy()
        contour_frame = contour_tables[config]
        contour_frame = contour_frame[contour_frame.filename == filename]
        for contour in contour_frame.itertuples(index=False):
            color = (0, 200, 0) if bool(contour.passed_geometry) else (0, 0, 255)
            if iou(gt, contour._asdict()) > 0:
                draw_box(contour_image, contour._asdict(), color, str(contour.reject_reason or "pass"))
        panels.append((f"{config} post-morph contours (green pass/red reject)", contour_image))

    cells: list[tuple[str, np.ndarray, bool]] = [
        ("Original GT ROI (nearest enlarged)", enlarged, True),
    ]
    for config in ("baseline", "experimental"):
        for color in ("red", "blue", "yellow"):
            cells.append((
                f"{config} {color} raw mask",
                masks[config][f"{color}_raw"][y1:y2, x1:x2],
                True,
            ))
        union = np.zeros(image.shape[:2], dtype=np.uint8)
        for color in ("red", "blue", "yellow"):
            union |= masks[config][f"{color}_morph"]
        cells.append((f"{config} morphology union", union[y1:y2, x1:x2], True))
    cells.extend((title, content, False) for title, content in panels)

    panel_w, panel_h = 300, 240
    columns = 4
    rows = math.ceil(len(cells) / columns)
    canvas = np.full((rows * panel_h + 44, columns * panel_w, 3), 24, dtype=np.uint8)
    for index, (title, content, gray) in enumerate(cells):
        row, col = divmod(index, columns)
        x, y = col * panel_w, row * panel_h
        if content.ndim == 2:
            content = cv2.cvtColor(content, cv2.COLOR_GRAY2BGR)
        fitted, _ = fit_image(content, panel_w - 8, panel_h - 34, nearest=gray)
        cv2.putText(canvas, title[:46], (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (245, 245, 245), 1)
        canvas[y + 28:y + 28 + fitted.shape[0], x + 4:x + 4 + fitted.shape[1]] = fitted
    cv2.putText(
        canvas, f"{filename} GT#{gt_index} class={gt['class_id']} suspected={cause}",
        (8, rows * panel_h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), canvas):
        raise OSError(f"Could not save missed GT visualization: {destination}")


def save_small_signs(
    gt_table: pd.DataFrame,
    annotations: pd.DataFrame,
    candidates: dict[str, pd.DataFrame],
    detections: dict[str, pd.DataFrame],
) -> int:
    out = VIS / "small_signs"
    out.mkdir(parents=True, exist_ok=True)
    small = gt_table[gt_table.min_edge_px < 16]
    for gt_row in small.itertuples(index=False):
        filename, gt_index = str(gt_row.filename), int(gt_row.gt_index)
        image = cv2.imread(str(IMAGE_DIR / filename), cv2.IMREAD_COLOR)
        gt = to_boxes(annotations[annotations.filename == filename])[gt_index]
        crop_x1, crop_y1, crop_x2, crop_y2 = clipped_roi(gt, image.shape)
        crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        scale = max(4, min(16, 256 // max(1, crop.shape[0]), 256 // max(1, crop.shape[1])))
        crop_zoom = cv2.resize(crop, (max(1, crop.shape[1] * scale), max(1, crop.shape[0] * scale)), interpolation=cv2.INTER_NEAREST)
        original_marked = image.copy()
        draw_box(original_marked, gt, (0, 0, 255), f"GT {gt_index}")
        canvas = np.full((520, 960, 3), 24, dtype=np.uint8)
        panels: list[tuple[str, np.ndarray]] = [
            (f"Original {filename} GT{gt_index} edge={min(gt['w'], gt['h']):.1f}px", original_marked),
            (f"GT crop enlarged (x{scale}, display only)", crop_zoom),
        ]
        status_lines = []
        for config, color in (("baseline", (255, 0, 0)), ("experimental", (0, 165, 255))):
            frame = candidates[config]
            frame = frame[(frame.filename == filename) & frame.after_nms.astype(bool)]
            cand_gt = frame[frame.matched_gt_index == gt_index]
            det_gt = frame[frame.detection_matched_gt_index == gt_index]
            annotated = image.copy()
            draw_box(annotated, gt, (0, 255, 0), f"GT {gt_index}")
            best = None
            best_iou = 0.0
            for row in frame.itertuples(index=False):
                overlap = iou(gt, row._asdict())
                if overlap > best_iou:
                    best_iou, best = overlap, row
            if best is not None:
                draw_box(annotated, best._asdict(), color, f"IoU {best_iou:.2f}")
            panels.append((f"{config}: matched={len(cand_gt)>0}, det={len(det_gt)>0}, nearest IoU={best_iou:.2f}", annotated))
            status_lines.append(
                f"{config}: candidate_match={len(cand_gt)>0}, detection_match={len(det_gt)>0}, "
                f"matched_class={int(cand_gt.iloc[0].predicted_class_id) if len(cand_gt) else 'NA'}"
            )
        for i, (title, content) in enumerate(panels):
            col = i % 2
            row = i // 2
            x, y = col * 480, row * 245
            fitted, _ = fit_image(content, 468, 210, nearest=i == 1)
            cv2.putText(canvas, title[:75], (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1)
            canvas[y + 28:y + 28 + fitted.shape[0], x + 5:x + 5 + fitted.shape[1]] = fitted
        cv2.putText(canvas, " | ".join(status_lines), (8, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1)
        path = out / f"{Path(filename).stem}_gt{gt_index:02d}.jpg"
        if not cv2.imwrite(str(path), canvas):
            raise OSError(f"Could not save small-sign visualization {path}")
    return int(len(small))


def save_svm_visual(
    row: pd.Series,
    image: np.ndarray,
    mapping: dict[int, str],
    output: Path,
) -> None:
    x1, y1, x2, y2 = clipped_roi(row.to_dict(), image.shape)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return
    processed = pipeline.preprocess_for_svm(crop, size=32, mode="rgb")
    processed = np.clip(processed.reshape(32, 32, 3) * 255.0, 0, 255).astype(np.uint8)
    processed = cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)
    original, _ = fit_image(crop, 240, 150)
    processed = cv2.resize(processed, (160, 160), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((230, 430, 3), 24, dtype=np.uint8)
    canvas[36:36 + original.shape[0], 8:8 + original.shape[1]] = original
    canvas[36:196, 260:420] = processed
    gt_id = int(row.matched_gt_class_id) if pd.notna(row.matched_gt_class_id) else -1
    pred_id = int(row.predicted_class_id)
    label = (
        f"{row.configuration} {row.filename} candidate={int(row.candidate_index)} "
        f"IoU={float(row.matched_iou):.3f} score={float(row.decision_score):.4f}"
    )
    cv2.putText(canvas, label[:76], (7, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 245, 245), 1)
    cv2.putText(canvas, f"GT {gt_id}:{mapping.get(gt_id, 'N/A')}", (8, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1)
    cv2.putText(canvas, f"Pred {pred_id}:{mapping.get(pred_id, 'background')}", (260, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"Could not save SVM error visualization {output}")


def save_unmatched_sheets(frame: pd.DataFrame, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for config in ("baseline", "experimental"):
        subset = frame[
            (frame.configuration == config)
            & (frame.analysis_group == "unmatched_foreground_candidate")
        ]
        for page, start in enumerate(range(0, len(subset), 32)):
            chunk = subset.iloc[start:start + 32]
            sheet = np.full((4 * 112, 8 * 150, 3), 24, dtype=np.uint8)
            for index, row in enumerate(chunk.itertuples(index=False)):
                image = cv2.imread(str(IMAGE_DIR / row.filename), cv2.IMREAD_COLOR)
                x1, y1, x2, y2 = clipped_roi(row._asdict(), image.shape)
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                thumb, _ = fit_image(crop, 140, 78)
                col, r = index % 8, index // 8
                x, y = col * 150, r * 112
                sheet[y:y + thumb.shape[0], x:x + thumb.shape[1]] = thumb
                cv2.putText(
                    sheet, f"{row.filename} c{int(row.candidate_index)} cls{int(row.predicted_class_id)}",
                    (x + 2, y + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (235, 235, 235), 1,
                )
            path = out / f"{config}_page{page + 1:02d}.jpg"
            if not cv2.imwrite(str(path), sheet):
                raise OSError(f"Could not save unmatched candidate contact sheet {path}")
            count += 1
    return count


def build_svm_audit(
    candidates: dict[str, pd.DataFrame],
    detections: dict[str, pd.DataFrame],
    image_names: list[str],
    mapping: dict[int, str],
) -> tuple[pd.DataFrame, dict[str, int], int]:
    visual_dir = VIS / "svm_errors"
    unmatched_dir = VIS / "unmatched_foreground"
    visual_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for config in ("baseline", "experimental"):
        frame = candidates[config].copy()
        frame = frame[frame.after_nms.astype(bool)].copy()
        frame["configuration"] = config
        frame["predicted_class_id"] = pd.to_numeric(frame["predicted_class_id"], errors="coerce")
        frame["matched_gt_index"] = pd.to_numeric(frame["matched_gt_index"], errors="coerce")
        frame["detection_true_positive"] = frame["detection_true_positive"].astype(bool)
        groups = []
        for row in frame.itertuples(index=False):
            if row.candidate_status == "matched_wrong_class":
                group = "matched_gt_wrong_class"
            elif row.candidate_status == "matched_background":
                group = "matched_gt_background"
            elif row.candidate_status == "matched_correct_class" and row.detection_true_positive:
                group = "correct_class_detection"
            elif row.candidate_status == "matched_correct_class":
                group = "matched_correct_class_not_detection_tp"
            elif pd.notna(row.predicted_class_id) and int(row.predicted_class_id) != 52:
                group = "unmatched_foreground_candidate"
            else:
                group = "unmatched_background_candidate"
            groups.append(group)
        frame["analysis_group"] = groups
        frame["crop_visualization"] = ""
        for index, row in frame.iterrows():
            if row.analysis_group not in {"matched_gt_wrong_class", "matched_gt_background"}:
                continue
            image = cv2.imread(str(IMAGE_DIR / row.filename), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Cannot read validation image {row.filename}")
            path = visual_dir / f"{row.configuration}_{Path(row.filename).stem}_c{int(row.candidate_index):03d}.jpg"
            save_svm_visual(row, image, mapping, path)
            frame.at[index, "crop_visualization"] = path.relative_to(STAGE6).as_posix()
        frames.append(frame)
    all_candidates = pd.concat(frames, ignore_index=True)
    columns = [
        "configuration", "filename", "candidate_index", "candidate_pre_nms_index",
        "x", "y", "w", "h", "candidate_status", "analysis_group",
        "matched_gt_index", "matched_gt_class_id", "matched_iou",
        "predicted_class_id", "predicted_class_name", "decision_score",
        "detection_true_positive", "detection_matched_gt_index",
        "best_same_class_iou", "annotation_review_status", "crop_visualization",
    ]
    all_candidates[columns].to_csv(AUDIT / "svm_error_analysis.csv", index=False, encoding="utf-8-sig")
    summary = {
        f"{config}_{group}": int(count)
        for (config, group), count in all_candidates.groupby(
            ["configuration", "analysis_group"], dropna=False
        ).size().items()
    }
    sheets = save_unmatched_sheets(all_candidates, unmatched_dir)
    return all_candidates, summary, sheets


def detection_summary(
    per_image: dict[str, pd.DataFrame],
    candidates: dict[str, pd.DataFrame],
    detections: dict[str, pd.DataFrame],
    gt_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for config in ("baseline", "experimental"):
        frame = per_image[config]
        preds = candidates[config]
        dets = detections[config]
        foreground_counts = (
            preds[preds.predicted_class_id.notna() & (preds.predicted_class_id != 52)]
            .groupby("filename").size()
        )
        frame = frame.copy()
        frame["n_foreground_predictions"] = [
            int(foreground_counts.get(filename, 0)) for filename in frame.index
        ]
        gt_total = int(frame.n_ground_truth.sum())
        candidate_tp = int(frame.candidate_matched_tp_iou50.sum())
        candidate_total = int(frame.n_candidates_after_nms.sum())
        foreground_total = int((preds.predicted_class_id.notna() & (preds.predicted_class_id != 52)).sum())
        detection_tp = int(frame.n_detection_tp_iou50.sum())
        cand_macro_p = float((frame.candidate_matched_tp_iou50 / frame.n_candidates_after_nms).fillna(0).mean())
        cand_macro_r = float((frame.candidate_matched_tp_iou50 / frame.n_ground_truth).fillna(0).mean())
        cand_f1_each = 2 * (
            (frame.candidate_matched_tp_iou50 / frame.n_candidates_after_nms).fillna(0)
            * (frame.candidate_matched_tp_iou50 / frame.n_ground_truth).fillna(0)
        ) / (
            (frame.candidate_matched_tp_iou50 / frame.n_candidates_after_nms).fillna(0)
            + (frame.candidate_matched_tp_iou50 / frame.n_ground_truth).fillna(0)
        ).replace(0, np.nan)
        det_p = frame.n_detection_tp_iou50 / frame.n_foreground_predictions.replace(0, np.nan)
        det_r = frame.n_detection_tp_iou50 / frame.n_ground_truth.replace(0, np.nan)
        det_p = det_p.fillna(0)
        det_r = det_r.fillna(0)
        det_f1_each = 2 * det_p * det_r / (det_p + det_r).replace(0, np.nan)
        det_f1_each = det_f1_each.fillna(0)
        rows.append({
            "configuration": config,
            "images": len(frame),
            "ground_truth": gt_total,
            "candidate_macro_recall": cand_macro_r,
            "candidate_macro_precision": cand_macro_p,
            "candidate_macro_f1": float(cand_f1_each.fillna(0).mean()),
            "candidate_micro_recall": candidate_tp / gt_total if gt_total else np.nan,
            "candidate_micro_precision": candidate_tp / candidate_total if candidate_total else 0.0,
            "proposals_per_image": candidate_total / len(frame),
            "detection_macro_precision": float(det_p.mean()),
            "detection_macro_recall": float(det_r.mean()),
            "detection_macro_f1": float(det_f1_each.mean()),
            "detection_micro_precision": detection_tp / foreground_total if foreground_total else 0.0,
            "detection_micro_recall": detection_tp / gt_total if gt_total else np.nan,
            "detection_micro_f1": (
                2 * (detection_tp / foreground_total) * (detection_tp / gt_total)
                / ((detection_tp / foreground_total) + (detection_tp / gt_total))
                if foreground_total and gt_total and detection_tp else 0.0
            ),
            "generator_seconds_per_image": float(frame.generator_seconds.mean()),
            "svm_batch_seconds_per_image": float(frame.svm_batch_seconds.mean()),
            "generator_plus_svm_seconds_per_image": float((frame.generator_seconds + frame.svm_batch_seconds).mean()),
            "runtime_scope": "Generator + batch SVM only; excludes image I/O, crop, drawing, and audit.",
        })
    return pd.DataFrame(rows)


def size_summary(
    gt_table: pd.DataFrame,
    candidates: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    bins = [
        ("<16", lambda edge: edge < 16),
        ("16-32", lambda edge: 16 <= edge < 32),
        ("32-64", lambda edge: 32 <= edge < 64),
        (">=64", lambda edge: edge >= 64),
    ]
    rows = []
    for label, selector in bins:
        subset = gt_table[gt_table.min_edge_px.map(selector)].copy()
        row: dict[str, Any] = {"size_group": label, "ground_truth_count": len(subset)}
        for config in ("baseline", "experimental"):
            candidate_count = detection_count = 0
            frame = candidates[config]
            for record in subset.itertuples(index=False):
                hits = frame[
                    (frame.filename == record.filename)
                    & frame.after_nms.astype(bool)
                    & (frame.matched_gt_index == record.gt_index)
                ]
                if not hits.empty:
                    candidate_count += 1
                detected = hits[hits.detection_matched_gt_index == record.gt_index]
                if not detected.empty:
                    detection_count += 1
            prefix = "baseline" if config == "baseline" else "stage5"
            row[f"{prefix}_candidate_matched_gt"] = candidate_count
            row[f"{prefix}_candidate_recall"] = candidate_count / len(subset) if len(subset) else np.nan
            row[f"{prefix}_detection_matched_gt"] = detection_count
            row[f"{prefix}_detection_recall"] = detection_count / len(subset) if len(subset) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def save_small_visual_comparison(size_frame: pd.DataFrame, candidates: dict[str, pd.DataFrame]) -> int:
    del candidates
    return len(list((VIS / "small_signs").glob("*.jpg")))


def write_report(
    metadata: dict[str, Any],
    missed: pd.DataFrame,
    svm_summary: dict[str, int],
    comparison: pd.DataFrame,
    size_frame: pd.DataFrame,
    unmatched_sheets: int,
    overview_count: int,
    missed_visual_count: int,
    small_visual_count: int,
    annotations: pd.DataFrame,
    contour_tables: dict[str, pd.DataFrame],
    geometry: dict[str, pd.DataFrame],
) -> None:
    baseline = comparison.set_index("configuration").loc["baseline"]
    experimental = comparison.set_index("configuration").loc["experimental"]
    cause_counts = missed.suspected_failure_stage.value_counts().to_dict()
    recovered = int(missed.recovered_by_stage5.sum())
    small = size_frame.iloc[0]
    baseline_morph = contour_tables["baseline"]
    geom_rejects = baseline_morph[~baseline_morph.passed_geometry.astype(bool)]
    baseline_geom = geometry["baseline"]
    nms_drop_count = int((~baseline_geom.after_nms.astype(bool)).sum())
    lines = [
        "# Stage 6 — Visual Error Analysis (pilot validation)",
        "",
        "## Phạm vi và dữ liệu",
        "",
        "- Chỉ đọc artifact inference Stage 6 đã xác nhận cho đúng 30 ảnh validation; không chạy inference mới.",
        "- Không truy cập test, không chạy full, không thay model, preprocessing, annotations hoặc evaluator.",
        f"- Pilot có {len(annotations)} annotation GT trên 30 ảnh. Baseline và experimental đều được kiểm tra nhất quán trước phân tích.",
        f"- Artifact nguồn: `inference_20261105_195351/`; consistency flag: `{metadata['consistency_checks_passed']}`.",
        "- NMS matcher và detection matcher giữ quy tắc Stage 4/5: score giảm dần, greedy one-to-one, IoU ≥ 0,5; detection yêu cầu đúng class.",
        "- Decision score của SVM là decision function, không phải xác suất.",
        "",
        "## So sánh định lượng",
        "",
        "| Metric | Baseline | Stage 5 experimental |",
        "|---|---:|---:|",
    ]
    metric_names = [
        ("candidate_macro_recall", "Candidate macro recall"),
        ("candidate_macro_precision", "Candidate macro precision"),
        ("candidate_macro_f1", "Candidate macro F1"),
        ("candidate_micro_recall", "Candidate micro recall"),
        ("candidate_micro_precision", "Candidate micro precision"),
        ("proposals_per_image", "Proposals/ảnh"),
        ("detection_macro_precision", "Detection macro precision"),
        ("detection_macro_recall", "Detection macro recall"),
        ("detection_macro_f1", "Detection macro F1"),
        ("detection_micro_precision", "Detection micro precision"),
        ("detection_micro_recall", "Detection micro recall"),
        ("detection_micro_f1", "Detection micro F1"),
        ("generator_seconds_per_image", "Generator giây/ảnh"),
        ("svm_batch_seconds_per_image", "SVM batch giây/ảnh"),
        ("generator_plus_svm_seconds_per_image", "Generator + SVM giây/ảnh"),
    ]
    for key, label in metric_names:
        lines.append(f"| {label} | {baseline[key]:.4f} | {experimental[key]:.4f} |")
    lines.extend([
        "",
        "Runtime chỉ gồm generation và batch SVM; không gồm I/O ảnh, crop, vẽ hình và audit. Candidate precision là proxy theo matching trên annotation; unmatched không được khẳng định là false positive.",
        "",
        "## Missed Ground Truth và giai đoạn lỗi",
        "",
        f"- Baseline miss: **{len(missed)} GT**; Stage 5 experimental phục hồi **{recovered}/{len(missed)}** theo one-to-one matching.",
        "- Phân loại bằng chứng (các nhóm có thứ tự ưu tiên; không suy luận từ overlay đơn lẻ):",
        "",
        "| suspected_failure_stage | Số GT | Mức bằng chứng |",
        "|---|---:|---|",
    ])
    for cause, count in sorted(cause_counts.items()):
        evidence_level = (
            "direct trace"
            if cause in {"nms", "geometry"}
            else "supported_hypothesis"
            if cause in {"hsv", "morphology", "contour_fragmentation"}
            else "unknown"
        )
        lines.append(f"| {cause} | {count} | {evidence_level} |")
    lines.extend([
        "",
        "NMS được xác định khi GT khớp với accepted geometry candidates trước NMS bằng matcher tham chiếu nhưng không còn match sau NMS. Geometry được xác định khi bbox contour sau morphology đạt IoU ≥ 0,5 nhưng trace ghi reject_reason. Morphology là giả thuyết khi raw-mask component khớp nhưng contour sau morphology không khớp. HSV coverage dưới 15% là ngưỡng rà soát định tính, không chứng minh ngưỡng HSV là nguyên nhân duy nhất. `insufficient_evidence` nghĩa là trace không cô lập được một bước.",
        "",
        "CSV có nearest IoU và coverage theo mask. Ảnh missed GT gồm ROI phóng to để quan sát (không dùng để đánh giá model), mask raw/morph hai cấu hình, cùng candidate gần nhất. ",
        "",
        "## Biển nhỏ",
        "",
        f"- GT có cạnh ngắn <16 px: **{int(small.ground_truth_count)}**.",
        "",
        "| Nhóm cạnh ngắn | Số GT | Baseline candidate recall | Stage 5 candidate recall | Baseline detection recall | Stage 5 detection recall |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in size_frame.itertuples(index=False):
        lines.append(
            f"| {row.size_group} | {row.ground_truth_count} | "
            f"{row.baseline_candidate_recall:.3f} | {row.stage5_candidate_recall:.3f} | "
            f"{row.baseline_detection_recall:.3f} | {row.stage5_detection_recall:.3f} |"
        )
    lines.extend([
        "",
        "Các hình theo từng GT nhỏ cho thấy kích thước crop gốc/phóng đại, candidate gần nhất và trạng thái detection. Nhận xét che khuất, phối cảnh hoặc nền lẫn chỉ ghi nhận quan sát cụ thể; không ngoại suy định lượng.",
        "",
        "## SVM và foreground chưa ghép annotation",
        "",
        f"- Baseline: {baseline['candidate_macro_recall']:.3f} macro candidate recall; có {svm_summary.get('baseline_matched_gt_wrong_class', 0)} GT-matched candidate sai lớp và {svm_summary.get('baseline_matched_gt_background', 0)} GT-matched candidate dự đoán background.",
        f"- Experimental: {experimental['candidate_macro_recall']:.3f} macro candidate recall; có {svm_summary.get('experimental_matched_gt_wrong_class', 0)} sai lớp và {svm_summary.get('experimental_matched_gt_background', 0)} background.",
        f"- Correct-class detections: baseline {svm_summary.get('baseline_correct_class_detection', 0)}, experimental {svm_summary.get('experimental_correct_class_detection', 0)}.",
        f"- Foreground candidate chưa khớp annotation cùng lớp: baseline {svm_summary.get('baseline_unmatched_foreground_candidate', 0)}, experimental {svm_summary.get('experimental_unmatched_foreground_candidate', 0)}. Đây là nhóm cần rà soát, không phải false positives đã xác minh.",
        "- Các nhóm trong bảng audit này loại trừ nhau: matched-wrong-class được tách riêng. Vì vậy unmatched foreground riêng cộng 17/19 wrong-class tương ứng với Stage 4/5 review count 524/462; các con số không phải false-positive labels.",
        "- Các crop SVM sai/background được lưu song song với preprocessing RGB 32×32. Các contact sheet unmatched hiển thị crop nhỏ để rà soát.",
        "",
        "## Kết luận theo mức độ bằng chứng",
        "",
        "- **observed:** candidate recall tăng trên pilot từ "
        f"{baseline['candidate_macro_recall']:.3f} lên {experimental['candidate_macro_recall']:.3f}, nhưng detection macro recall "
        f"là {baseline['detection_macro_recall']:.3f} so với {experimental['detection_macro_recall']:.3f}; detector experimental có {recovered} lần phục hồi GT baseline bị miss.",
        "- **observed:** các lỗi phân loại đã xác minh gồm sai lớp và dự đoán background ở candidate geometry-matched; danh sách cụ thể có score và IoU trong `svm_error_analysis.csv`.",
        "- **supported_hypothesis:** với những GT được gắn `hsv`, `morphology` hoặc `contour_fragmentation`, trace hỗ trợ giả thuyết tương ứng nhưng không đủ chứng minh nguyên nhân duy nhất.",
        "- **unknown:** tính tổng quát ngoài 30 ảnh validation, ảnh hưởng với các điều kiện/cỡ biển ít xuất hiện, và tính đầy đủ của annotation đối với foreground unmatched.",
        "- **unknown:** các nguyên nhân vật lý như che khuất, biến dạng góc nhìn hoặc màu nền tương tự không được suy ra tự động; cần review ảnh gốc.",
        "",
        "Kết quả này chỉ là audit mô tả trên pilot, không đề xuất tuning hay khẳng định experimental phù hợp để thay baseline. Chưa có cơ sở chạy full hoặc chuyển cấu hình chính chỉ từ 30 ảnh.",
        "",
        "## Artifact",
        "",
        f"- Overview: {overview_count} ảnh (30 ảnh validation).",
        f"- Missed GT: {missed_visual_count} ảnh; bảng: `missed_gt_visual_audit.csv`.",
        f"- Small signs: {small_visual_count} ảnh; nhóm `<16 px`.",
        "- Hình ảnh lưu tại `visualizations/`.",
        "- SVM cases: `svm_error_analysis.csv`; crop pairs dưới `visualizations/svm_errors/`.",
        f"- Unmatched foreground contact sheets: {unmatched_sheets} trang; mọi candidate có trong CSV, không kết luận false positive.",
        "- Metrics: `detection_comparison.csv`; kích thước: `size_group_comparison.csv`.",
        "",
        "### Giới hạn trace",
        "",
        f"- Artifact contour có {len(baseline_morph)} contour baseline và {len(contour_tables['experimental'])} experimental; {int((~baseline_morph.passed_geometry.astype(bool)).sum())} contour baseline bị geometry reject và {int((~geometry['baseline'].after_nms.astype(bool)).sum())} candidate geometry baseline bị NMS bỏ.",
        "- Raw HSV components được tái trích xuất offline từ mask PNG đã lưu; không chạy lại generator, không dùng chúng làm prediction.",
        "- Kết quả chỉ phản ánh metric/evaluator đã lưu. Không đánh giá mức độ đầy đủ annotation bằng cách coi unmatched là âm tính.",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    require_clean_destinations()
    metadata_path = RUN / "inference_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("test_accessed") is not False
        or metadata.get("full_dataset_run") is not False
        or metadata.get("classifier_retrained") is not False
        or metadata.get("consistency_checks_passed") is not True
        or metadata.get("images") != 30
    ):
        raise ValueError("Selected Stage 6 inference artifacts do not pass scope/consistency checks.")
    names = metadata["image_names"]
    if len(names) != 30 or len(set(names)) != 30:
        raise ValueError("Expected the saved unique 30-image validation list.")

    mapping_frame = read_csv(CLASS_MAPPING_FILE)
    mapping = {
        int(row.class_id): str(row.name_en)
        for row in mapping_frame.itertuples(index=False)
    }
    annotations = read_csv(ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv")
    annotations = annotations[annotations.filename.isin(names)].copy()
    if set(annotations.filename.astype(str)) - set(names):
        raise AssertionError("Unexpected annotations outside selected validation images.")

    configs = ("baseline", "experimental")
    candidates = {
        config: read_csv(RUN / "inference" / config / "candidate_predictions.csv")
        for config in configs
    }
    geometry = {
        config: read_csv(RUN / "inference" / config / "geometry_candidates.csv")
        for config in configs
    }
    contour_tables = {
        config: read_csv(RUN / "inference" / config / "contours.csv")
        for config in configs
    }
    detections = {
        config: read_csv(RUN / "inference" / config / "detections.csv")
        for config in configs
    }
    per_image = {
        config: read_csv(RUN / "inference" / config / "per_image.csv").set_index("filename")
        for config in configs
    }
    missed_gt = read_csv(RUN / "missed_gt_trace_index.csv")

    overview_count = save_overviews(names, annotations, candidates, detections, per_image)
    missed_audit, missed_visual_count = audit_missed(
        missed_gt, annotations, contour_tables, geometry, candidates, RUN / "traces"
    )
    missed_audit.to_csv(AUDIT / "missed_gt_visual_audit.csv", index=False, encoding="utf-8-sig")

    # Kết hợp dự đoán với GT từ inference artifact để tạo audit cỡ biển đầy đủ.
    gt_rows = []
    for filename in names:
        boxes = to_boxes(annotations[annotations.filename == filename])
        matched_by_config: dict[str, set[int]] = {}
        detection_by_config: dict[str, set[int]] = {}
        for config in configs:
            post = candidates[config]
            post = post[(post.filename == filename) & post.after_nms.astype(bool)]
            matched_by_config[config] = set(
                pd.to_numeric(post.matched_gt_index, errors="coerce").dropna().astype(int).tolist()
            )
            detection_by_config[config] = set(
                pd.to_numeric(post.detection_matched_gt_index, errors="coerce").dropna().astype(int).tolist()
            )
        for index, box in enumerate(boxes):
            gt_rows.append({
                "filename": filename, "gt_index": index,
                "class_id": box["class_id"], "w": box["w"], "h": box["h"],
                "min_edge_px": min(box["w"], box["h"]),
                "matched_baseline": index in matched_by_config["baseline"],
                "matched_experimental": index in matched_by_config["experimental"],
                "detected_baseline": index in detection_by_config["baseline"],
                "detected_experimental": index in detection_by_config["experimental"],
            })
    gt_table = pd.DataFrame(gt_rows)
    size_frame = size_summary(gt_table, candidates)
    size_frame.to_csv(AUDIT / "size_group_comparison.csv", index=False, encoding="utf-8-sig")
    small_visual_count = save_small_signs(gt_table, annotations, candidates, detections)

    svm_frame, svm_summary, unmatched_sheets = build_svm_audit(candidates, detections, names, mapping)
    comparison = detection_summary(per_image, candidates, detections, gt_table)
    comparison.to_csv(AUDIT / "detection_comparison.csv", index=False, encoding="utf-8-sig")

    write_report(
        metadata, missed_audit, svm_summary, comparison, size_frame,
        unmatched_sheets, overview_count, missed_visual_count, small_visual_count,
        annotations, contour_tables, geometry,
    )
    print(json.dumps({
        "inference_artifacts_read": sum(1 for _ in RUN.rglob("*") if _.is_file()),
        "new_audit_artifacts": sum(1 for _ in AUDIT.rglob("*") if _.is_file()),
        "overview_images": overview_count,
        "baseline_missed_gt": missed_visual_count,
        "stage5_recovered_baseline_misses": int(missed_audit.recovered_by_stage5.sum()),
        "small_sign_visuals": small_visual_count,
        "unmatched_foreground_contact_sheets": unmatched_sheets,
        "svm_categories": svm_summary,
        "cause_counts": missed_audit.suspected_failure_stage.value_counts().to_dict(),
        "audit_directory": str(AUDIT),
        "report": str(REPORT),
        "comparison": comparison.to_dict(orient="records"),
        "size_groups": size_frame.to_dict(orient="records"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

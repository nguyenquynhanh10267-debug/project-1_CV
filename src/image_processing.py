"""Các phép xử lý ảnh cơ bản cho pipeline Flatten + SVM."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def preprocess_for_svm(
    image: np.ndarray,
    size: int = 32,
    mode: str = "gray",
    *,
    blur: bool = False,
    clahe: bool = False,
) -> np.ndarray:
    """Resize, đổi không gian màu, chuẩn hóa và Flatten ảnh OpenCV."""
    if image is None or image.size == 0:
        raise ValueError("Ảnh đầu vào rỗng.")
    if size <= 0:
        raise ValueError("size phải lớn hơn 0.")
    if mode not in {"gray", "rgb"}:
        raise ValueError("mode chỉ nhận 'gray' hoặc 'rgb'.")

    if mode == "gray":
        if image.ndim == 2:
            processed = image.copy()
        else:
            processed = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if blur:
            processed = cv2.GaussianBlur(processed, (3, 3), 0)
        if clahe:
            processed = apply_clahe(processed)
        resized = cv2.resize(processed, (size, size), interpolation=cv2.INTER_AREA)
    else:
        if image.ndim == 2:
            processed = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            processed = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if blur:
            processed = cv2.GaussianBlur(processed, (3, 3), 0)
        resized = cv2.resize(processed, (size, size), interpolation=cv2.INTER_AREA)

    return (resized.astype(np.float32) / 255.0).reshape(-1)


def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Làm mờ Gaussian nhẹ; kernel phải là số lẻ dương."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size phải là số lẻ dương.")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Tăng tương phản cục bộ trên ảnh xám bằng CLAHE."""
    if image.ndim != 2:
        raise ValueError("CLAHE chỉ nhận ảnh xám một kênh.")
    clahe_filter = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe_filter.apply(image)


def _nms(boxes: list[dict[str, Any]], iou_threshold: float = 0.45) -> list[dict[str, Any]]:
    """Loại bỏ các proposal chồng lấn cao bằng Non-Maximum Suppression."""
    kept: list[dict[str, Any]] = []
    for candidate in sorted(boxes, key=lambda item: item["score"], reverse=True):
        x1, y1 = candidate["x"], candidate["y"]
        x2, y2 = x1 + candidate["w"], y1 + candidate["h"]
        should_keep = True
        for selected in kept:
            sx1, sy1 = selected["x"], selected["y"]
            sx2, sy2 = sx1 + selected["w"], sy1 + selected["h"]
            intersection = max(0, min(x2, sx2) - max(x1, sx1)) * max(
                0, min(y2, sy2) - max(y1, sy1)
            )
            area_a = candidate["w"] * candidate["h"]
            area_b = selected["w"] * selected["h"]
            union = area_a + area_b - intersection
            iou = intersection / union if union else 0.0
            if iou > iou_threshold:
                should_keep = False
                break
        if should_keep:
            kept.append(candidate)
    return kept


def find_candidates(
    frame: np.ndarray,
    thresholds: dict[str, Any] | None = None,
    min_side: int = 12,
    *,
    iou_threshold: float = 0.45,
    nms_iou_threshold: float | None = None,
    **generator_options: Any,
) -> list[dict[str, Any]]:
    """Sinh candidate sau NMS, giữ nguyên thứ tự theo điểm như trước."""
    return non_maximum_suppression(
        generate_candidate_proposals(
            frame, thresholds, min_side=min_side, **generator_options
        ),
        iou_threshold if nms_iou_threshold is None else nms_iou_threshold,
    )


def generate_candidate_proposals(
    frame: np.ndarray,
    thresholds: dict[str, Any] | None = None,
    min_side: int = 12,
    *,
    morphology_mode: str = "open_close",
    kernel_size: int = 3,
    morphology_iterations: int = 1,
    min_contour_area: float = 18.0,
    aspect_ratio_min: float = 0.5,
    aspect_ratio_max: float = 2.0,
    max_side_fraction: float | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Sinh các box hình học thô trước NMS để có thể đo riêng từng công đoạn."""
    if frame is None or frame.size == 0:
        raise ValueError("Khung hình đầu vào rỗng.")
    if min_side < 1:
        raise ValueError("min_side phải lớn hơn 0.")
    if morphology_mode not in {"none", "open_only", "close_only", "open_close"}:
        raise ValueError("morphology_mode không hợp lệ.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size phải là số lẻ dương.")
    if morphology_iterations < 1:
        raise ValueError("morphology_iterations phải lớn hơn 0.")
    if min_contour_area < 0:
        raise ValueError("min_contour_area không được âm.")
    if not 0 < aspect_ratio_min <= aspect_ratio_max:
        raise ValueError("Giới hạn aspect ratio không hợp lệ.")
    if max_side_fraction is not None and max_side_fraction <= 0:
        raise ValueError("max_side_fraction phải lớn hơn 0.")

    if thresholds is None:
        thresholds = {
            "red": {"h_ranges": [[0, 10], [160, 180]], "s_min": 60, "v_min": 50},
            "blue": {"h_ranges": [[100, 130]], "s_min": 60, "v_min": 50},
            "yellow": {"h_ranges": [[15, 35]], "s_min": 60, "v_min": 50},
        }

    blurred = apply_gaussian_blur(frame)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    proposals: list[dict[str, Any]] = []
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    trace = diagnostics.setdefault("contours", []) if diagnostics is not None else None
    masks = diagnostics.setdefault("masks", {}) if diagnostics is not None else None
    min_area = min_contour_area * (frame.shape[0] * frame.shape[1]) / (960.0 * 540.0)
    min_area = max(min_contour_area, min_area)
    max_side = (
        max_side_fraction * min(frame.shape[:2])
        if max_side_fraction is not None else None
    )

    for color, params in thresholds.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in params.get("h_ranges", []):
            mask |= cv2.inRange(
                hsv,
                np.array([int(low), int(params.get("s_min", 50)), int(params.get("v_min", 50))]),
                np.array([int(high), 255, 255]),
            )
        if masks is not None:
            masks[f"{color}_raw"] = mask.copy()
        if morphology_mode in {"open_only", "open_close"}:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, kernel, iterations=morphology_iterations
            )
        if morphology_mode in {"close_only", "open_close"}:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel, iterations=morphology_iterations
            )
        if masks is not None:
            masks[f"{color}_morph"] = mask.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            perimeter = float(cv2.arcLength(contour, True))
            x, y, width, height = cv2.boundingRect(contour)
            aspect = width / max(float(height), 1.0)
            reject_reason = ""
            if min(width, height) < min_side:
                reject_reason = "min_side"
            elif area < min_area:
                reject_reason = "contour_area"
            elif not aspect_ratio_min <= aspect <= aspect_ratio_max:
                reject_reason = "aspect_ratio"
            elif max_side is not None and max(width, height) > max_side:
                reject_reason = "max_side"
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area / hull_area if hull_area else 0.0
            circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
            score = 0.5 * solidity + 0.5 * min(circularity, 1.0)
            if trace is not None:
                trace.append({
                    "color": color,
                    "x": int(x), "y": int(y), "w": int(width), "h": int(height),
                    "contour_area": area, "aspect_ratio": aspect,
                    "solidity": solidity, "circularity": circularity,
                    "area_threshold": min_area, "passed_geometry": not reject_reason,
                    "reject_reason": reject_reason,
                    "score": float(score),
                })
            if reject_reason:
                continue
            proposals.append({
                "x": int(x), "y": int(y), "w": int(width), "h": int(height),
                "color": color, "score": float(score), "contour_area": area,
                "solidity": solidity,
            })

    return proposals


def non_maximum_suppression(
    proposals: list[dict[str, Any]],
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Áp dụng NMS hiện có mà không đổi ngưỡng hoặc quy tắc."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold phải nằm trong [0, 1].")
    return _nms(proposals, iou_threshold)

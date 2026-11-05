"""Các phép xử lý ảnh dùng chung cho nghiên cứu và ứng dụng sau này."""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.feature import hog


def resize_for_processing(image: np.ndarray, width: int = 960) -> tuple[np.ndarray, float]:
    """Thu ảnh rộng về kích thước xử lý và trả tỉ lệ đổi từ tọa độ gốc."""
    original_width = image.shape[1]
    scale = min(1.0, width / max(original_width, 1))
    if scale < 1:
        image = cv2.resize(
            image,
            (width, max(1, int(round(image.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return image, scale


def to_hsv(image_bgr: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR của OpenCV sang HSV."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)


def color_mask(image: np.ndarray, thresholds: dict, color_space: str = "HSV") -> dict[str, np.ndarray]:
    """Tạo các mask đỏ, xanh dương và vàng trong HSV hoặc RGB."""
    if color_space.upper() == "HSV":
        hsv = to_hsv(image)
        output = {}
        for color, params in thresholds.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in params.get("h_ranges", []):
                mask |= cv2.inRange(
                    hsv,
                    np.array([int(low), int(params["s_min"]), int(params["v_min"])]),
                    np.array([int(high), 255, 255]),
                )
            output[color] = mask
        return output
    if color_space.upper() != "RGB":
        raise ValueError(f"Không hỗ trợ color_space={color_space!r}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.int16)
    red = (rgb[:, :, 0] > 100) & (rgb[:, :, 0] > rgb[:, :, 1] * 1.25) & (rgb[:, :, 0] > rgb[:, :, 2] * 1.2)
    blue = (rgb[:, :, 2] > 80) & (rgb[:, :, 2] > rgb[:, :, 0] * 1.18) & (rgb[:, :, 2] > rgb[:, :, 1] * 1.05)
    yellow = (rgb[:, :, 0] > 100) & (rgb[:, :, 1] > 90) & (rgb[:, :, 2] < rgb[:, :, 1] * 0.8)
    return {
        "red": red.astype(np.uint8) * 255,
        "blue": blue.astype(np.uint8) * 255,
        "yellow": yellow.astype(np.uint8) * 255,
    }


def clean_mask(
    mask: np.ndarray,
    *,
    blur: bool = True,
    morphology: bool = True,
    kernel_size: int = 3,
) -> np.ndarray:
    """Làm mượt mask và tùy chọn opening/closing bằng kernel ellipse."""
    result = mask.copy()
    if blur:
        result = cv2.GaussianBlur(result, (3, 3), 0)
        _, result = cv2.threshold(result, 80, 255, cv2.THRESH_BINARY)
    if morphology:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    return result


def shape_descriptor(contour: np.ndarray) -> dict:
    """Tính descriptor hình học và nhãn hình dạng sơ bộ từ một contour."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, width, height = cv2.boundingRect(contour)
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True) if perimeter else []
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
    extent = area / max(float(width * height), 1.0)
    solidity = area / hull_area if hull_area else 0.0
    aspect = width / max(float(height), 1.0)
    vertices = len(approx)
    if circularity >= 0.72:
        shape = "circle"
    elif vertices == 3:
        shape = "triangle"
    elif 4 <= vertices <= 6 and 0.72 <= aspect <= 1.35:
        shape = "square"
    elif vertices >= 4 and 0.35 <= aspect <= 2.8:
        shape = "rectangle"
    else:
        shape = "other"
    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "vertices": vertices,
        "extent": extent,
        "solidity": solidity,
        "aspect_ratio": aspect,
        "shape": shape,
        "x": x,
        "y": y,
        "w": width,
        "h": height,
    }


def find_candidates(
    image_bgr: np.ndarray,
    thresholds: dict,
    *,
    color_space: str = "HSV",
    blur: bool = True,
    morphology: bool = True,
    filter_mode: str = "shape",
    canny: bool = False,
    clahe_v: bool = False,
    min_side: int = 8,
) -> list[dict]:
    """Phát hiện contour màu, lọc hình học tùy chọn và trả box theo ảnh đã đưa vào."""
    working = image_bgr.copy()
    if clahe_v and color_space.upper() == "HSV":
        hsv = to_hsv(working)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        working = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    masks = color_mask(working, thresholds, color_space)
    edge = None
    if canny:
        gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
        median = float(np.median(gray))
        low = int(max(0, (1.0 - 0.33) * median))
        high = int(min(255, (1.0 + 0.33) * median))
        edge = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), low, max(high, low + 1))
    candidates = []
    for color, raw_mask in masks.items():
        mask = clean_mask(raw_mask, blur=blur, morphology=morphology)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            geometry = shape_descriptor(contour)
            x, y, box_w, box_h = (geometry[k] for k in ("x", "y", "w", "h"))
            if min(box_w, box_h) < min_side or geometry["area"] < 18:
                continue
            if not 0.18 <= geometry["aspect_ratio"] <= 4.5:
                continue
            if filter_mode in {"shape", "canny"} and geometry["solidity"] < 0.25:
                continue
            if filter_mode == "canny" and edge is not None:
                edge_density = cv2.countNonZero(edge[y:y + box_h, x:x + box_w]) / max(box_w * box_h, 1)
                if edge_density < 0.012:
                    continue
            score = float(
                min(1.0, 0.45 * geometry["solidity"] + 0.35 * geometry["extent"]
                    + 0.20 * min(geometry["area"] / 1600.0, 1.0))
            )
            candidates.append({
                "x": int(x), "y": int(y), "w": int(box_w), "h": int(box_h),
                "color": color, "shape": geometry["shape"], "score": score,
                "area": geometry["area"], "solidity": geometry["solidity"],
                "aspect_ratio": geometry["aspect_ratio"],
            })
    return nms(candidates, 0.45)


def box_iou(box_a: dict, box_b: dict) -> float:
    """Tính IoU giữa hai box dạng x/y/w/h."""
    left = max(box_a["x"], box_b["x"])
    top = max(box_a["y"], box_b["y"])
    right = min(box_a["x"] + box_a["w"], box_b["x"] + box_b["w"])
    bottom = min(box_a["y"] + box_a["h"], box_b["y"] + box_b["h"])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = box_a["w"] * box_a["h"] + box_b["w"] * box_b["h"] - intersection
    return intersection / union if union > 0 else 0.0


def nms(candidates: list[dict], iou_threshold: float) -> list[dict]:
    """Gộp box trùng lặp bằng non-maximum suppression."""
    kept = []
    for candidate in sorted(candidates, key=lambda row: row["score"], reverse=True):
        if all(box_iou(candidate, previous) <= iou_threshold for previous in kept):
            kept.append(candidate)
    return kept


def hog_extract(image_bgr: np.ndarray, config: dict, input_type: str | None = None) -> np.ndarray:
    """Trích HOG từ ảnh xám, kênh V hoặc ghép histogram HSV."""
    source_type = input_type or config.get("input_type", "gray")
    if source_type == "v":
        plane = to_hsv(image_bgr)[:, :, 2]
    else:
        plane = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    descriptor = hog(
        plane,
        orientations=int(config["orientations"]),
        pixels_per_cell=tuple(config["pixels_per_cell"]),
        cells_per_block=tuple(config["cells_per_block"]),
        block_norm=config.get("block_norm", "L2-Hys"),
        feature_vector=True,
    ).astype(np.float32)
    if source_type == "gray_hsv":
        hsv = to_hsv(image_bgr)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        descriptor = np.concatenate([descriptor, cv2.normalize(hist, None).ravel().astype(np.float32)])
    return descriptor


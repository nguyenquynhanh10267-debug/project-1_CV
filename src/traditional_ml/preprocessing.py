"""Shared image preprocessing for the Flatten + SVM pipeline."""

from __future__ import annotations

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
    """Resize and normalize an OpenCV image into a flattened SVM feature."""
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
    """Apply Gaussian blur with a positive odd-sized kernel."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size phải là số lẻ dương.")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE to a single-channel grayscale image."""
    if image.ndim != 2:
        raise ValueError("CLAHE chỉ nhận ảnh xám một kênh.")
    clahe_filter = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe_filter.apply(image)

"""Tạo hình ảnh minh họa các bước xử lý màu, contour và vùng ứng viên."""

from __future__ import annotations

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from config import (
    FIGURES_DIR, OUTPUT_DIR, PROCESSED_DIR, SEED, image_path, load_inputs,
    parse_args, select_train_val, setup_logging,
)
from cv_ops import clean_mask, color_mask, find_candidates, resize_for_processing, to_hsv

LOGGER = setup_logging("02_pipeline_demo")
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
DEFAULT_IMAGES = ["1850.jpg", "0765.jpg", "2064.jpg", "1766.jpg", "2994.jpg", "0185.jpg"]


def _read_thresholds():
    path = OUTPUT_DIR / "thresholds.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Chạy 01_color_analysis.py trước: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))["thresholds"]


def _draw_boxes(image, boxes, color, thickness=2):
    output = image.copy()
    for box in boxes:
        x, y, w, h = [int(box[key]) for key in ("x", "y", "w", "h")]
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
    return output


def _save_pipeline(filename, split_name, annotations, thresholds):
    source = image_path(filename)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không đọc được ảnh {source}")
    processed, scale = resize_for_processing(image)
    hsv = to_hsv(processed)
    masks = color_mask(processed, thresholds)
    combined = cv2.bitwise_or(cv2.bitwise_or(masks["red"], masks["blue"]), masks["yellow"])
    blurred = cv2.GaussianBlur(combined, (5, 5), 0)
    morphed = clean_mask(combined, blur=True, morphology=True, kernel_size=5)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), (3, 3), 0), 60, 150)
    contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_image = processed.copy()
    cv2.drawContours(contour_image, contours, -1, (0, 255, 255), 1)
    candidates = find_candidates(processed, thresholds)
    candidate_image = _draw_boxes(processed, candidates, (0, 255, 0), 2)
    gt = annotations[annotations["filename"] == filename]
    gt_boxes = []
    for row in gt.itertuples(index=False):
        x1, y1, x2, y2 = [int(round(value * scale)) for value in (row.xmin, row.ymin, row.xmax, row.ymax)]
        gt_boxes.append({"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1})
    candidate_gt = _draw_boxes(candidate_image, gt_boxes, (0, 0, 255), 2)

    panels = [
        ("Ảnh gốc", cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), None),
        ("Kênh H", hsv[:, :, 0], "hsv"),
        ("Kênh S", hsv[:, :, 1], "gray"),
        ("Kênh V", hsv[:, :, 2], "gray"),
        ("Mask đỏ", masks["red"], "gray"),
        ("Mask xanh", masks["blue"], "gray"),
        ("Mask vàng", masks["yellow"], "gray"),
        ("Gaussian Blur", blurred, "gray"),
        ("Morphology", morphed, "gray"),
        ("Canny", edges, "gray"),
        ("Contours", cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB), None),
        ("Ứng viên xanh / GT đỏ", cv2.cvtColor(candidate_gt, cv2.COLOR_BGR2RGB), None),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    for axis, (title, panel, cmap) in zip(axes.ravel(), panels):
        axis.imshow(panel, cmap=cmap)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    fig.suptitle(f"Pipeline xử lý ảnh — {filename} ({split_name}) | {len(gt)} GT, {len(candidates)} ứng viên")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"pipeline_{PathSafe(filename)}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def PathSafe(value: str) -> str:
    """Chuẩn hóa tên file ảnh để dùng làm hậu tố artifact."""
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def _save_threshold_comparison(samples, thresholds):
    if len(samples) < 1:
        return
    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 4 * len(samples)))
    if len(samples) == 1:
        axes = np.array([axes])
    for row_index, (filename, image) in enumerate(samples):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
        )
        red_mask = color_mask(image, thresholds)["red"]
        panels = [
            (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), None, "Ảnh gốc"),
            (otsu, "gray", "Ngưỡng Otsu"),
            (adaptive, "gray", "Ngưỡng thích nghi"),
            (red_mask, "gray", "Ngưỡng HSV đỏ"),
        ]
        for axis, (panel, cmap, title) in zip(axes[row_index], panels):
            axis.imshow(panel, cmap=cmap)
            axis.set_title(f"{filename} — {title}")
            axis.axis("off")
    fig.suptitle("So sánh ngưỡng trên ảnh tối và sáng")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_morphology_and_canny(image, filename):
    default = {"red": {"h_ranges": [[0, 10], [160, 180]], "s_min": 70, "v_min": 50}}
    mask = color_mask(image, default)["red"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))
    for row_index, operation in enumerate(("opening", "closing", "open+close")):
        for column_index, kernel_size in enumerate((3, 5, 7)):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            if operation == "opening":
                result = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            elif operation == "closing":
                result = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            else:
                result = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
            axis = axes[row_index, column_index]
            axis.imshow(result, cmap="gray")
            axis.set_title(f"{operation}, kernel {kernel_size}")
            axis.axis("off")
    fig.suptitle(f"So sánh morphology trên mask đỏ — {filename}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "morphology_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median = float(np.median(gray))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, blur, automatic in zip(axes, (False, True, False, True), (False, False, True, True)):
        base = cv2.GaussianBlur(gray, (3, 3), 0) if blur else gray
        if automatic:
            low, high = int(max(0, 0.67 * median)), int(min(255, 1.33 * median))
            edges = cv2.Canny(base, low, max(high, low + 1))
            title = f"Canny median ({low},{high})"
        else:
            edges = cv2.Canny(base, 50, 150)
            title = "Canny cố định (50,150)"
        axis.imshow(edges, cmap="gray")
        axis.set_title(title + (" + blur" if blur else ""))
        axis.axis("off")
    fig.suptitle(f"So sánh Canny — {filename}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "canny_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args(__doc__ or "Minh họa pipeline.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    split, annotations, _, metadata, _, _ = load_inputs()
    selected = select_train_val(split, args.max_images)
    eligible = set(selected["filename"])
    candidates = [name for name in DEFAULT_IMAGES if name in eligible]
    if len(candidates) < 6:
        candidates.extend(
            name for name in selected.sort_values("filename")["filename"]
            if name not in candidates
        )
    chosen = candidates[:6]
    split_by_name = selected.set_index("filename")["split"].to_dict()
    thresholds = _read_thresholds()
    valid_images = []
    for filename in tqdm(chosen, desc="Tạo ảnh pipeline"):
        try:
            _save_pipeline(filename, split_by_name[filename], annotations, thresholds)
            image = cv2.imread(str(image_path(filename)), cv2.IMREAD_COLOR)
            if image is not None:
                valid_images.append((filename, image))
        except Exception as exc:
            LOGGER.exception("Không tạo được hình pipeline cho %s: %s", filename, exc)

    allowed = metadata[metadata["filename"].isin(eligible)]
    if not allowed.empty:
        dark_name = allowed.sort_values("mean_brightness").iloc[0]["filename"]
        bright_name = allowed.sort_values("mean_brightness").iloc[-1]["filename"]
        threshold_samples = []
        for name in (dark_name, bright_name):
            try:
                image = cv2.imread(str(image_path(name)), cv2.IMREAD_COLOR)
                if image is not None:
                    image, _ = resize_for_processing(image)
                    threshold_samples.append((name, image))
            except Exception:
                LOGGER.exception("Lỗi đọc ảnh so sánh ngưỡng %s", name)
        _save_threshold_comparison(threshold_samples, thresholds)
    if valid_images:
        red_counts = []
        for filename, image in valid_images:
            masks = color_mask(image, thresholds)
            red_counts.append((cv2.countNonZero(masks["red"]), filename, image))
        _, selected_name, selected_image = max(red_counts, key=lambda row: row[0])
        _save_morphology_and_canny(selected_image, selected_name)
    LOGGER.info("Đã tạo %d/%d hình pipeline; không truy cập test.", len(valid_images), len(chosen))


if __name__ == "__main__":
    main()

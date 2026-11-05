"""Cắt biển báo từ bbox để tạo dữ liệu phân loại và đặc trưng HOG."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from tqdm.auto import tqdm

from config import (
    CLASS_NAMES_VI_PATH,
    CROP_PAD_RATIO,
    CROP_SIZES,
    HSV_HIST_BINS,
    MIN_CROP_PX,
    OUT_DIR,
    RAW_DIR,
    SEED,
    ensure_inputs,
    parse_args,
    read_class_names,
    seed_everything,
    setup_logging,
)

LOGGER = setup_logging("04_build_classification")
CLASSIFICATION_DIR = OUT_DIR / "classification"
MANIFEST_COLUMNS = [
    "crop_path", "split", "class_id", "source_image", "group_id", "bbox",
    "orig_w", "orig_h", "crop_w", "crop_h", "was_upscaled",
]


def square_crop(image: np.ndarray, bbox: pd.Series) -> tuple[np.ndarray, int, int]:
    """Crop bbox có padding và hoàn thành bằng replicate border."""
    image_height, image_width = image.shape[:2]
    x1, y1, x2, y2 = [
        int(np.floor(bbox[key])) if key in ("xmin", "ymin")
        else int(np.ceil(bbox[key]))
        for key in ("xmin", "ymin", "xmax", "ymax")
    ]
    x1, x2 = int(np.clip(x1, 0, image_width)), int(np.clip(x2, 0, image_width))
    y1, y2 = int(np.clip(y1, 0, image_height)), int(np.clip(y2, 0, image_height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("BBox rỗng sau khi clip.")

    width, height = x2 - x1, y2 - y1
    pad_x = int(round(width * CROP_PAD_RATIO))
    pad_y = int(round(height * CROP_PAD_RATIO))
    x1, x2 = max(0, x1 - pad_x), min(image_width, x2 + pad_x)
    y1, y2 = max(0, y1 - pad_y), min(image_height, y2 + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Crop rỗng.")

    height, width = crop.shape[:2]
    side = max(width, height)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    crop = cv2.copyMakeBorder(
        crop, top, bottom, left, right, borderType=cv2.BORDER_REPLICATE
    )
    return crop, width, height


def resize_crop(crop: np.ndarray, size: int) -> tuple[np.ndarray, bool]:
    was_upscaled = crop.shape[0] < size
    interpolation = cv2.INTER_CUBIC if was_upscaled else cv2.INTER_AREA
    resized = cv2.resize(crop, (size, size), interpolation=interpolation)
    return np.clip(resized, 0, 255).astype(np.uint8), was_upscaled


def hog_descriptor(image_bgr: np.ndarray, hsv_hist: bool) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    descriptor = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    if hsv_hist:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None, list(HSV_HIST_BINS),
            [0, 180, 0, 256, 0, 256],
        )
        hist = cv2.normalize(hist, None).flatten().astype(np.float32)
        descriptor = np.concatenate([descriptor, hist])
    return descriptor


def main() -> None:
    args = parse_args("Tạo crop classification và HOG features.", hsv_hist=True)
    seed_everything(SEED)
    ensure_inputs()
    annotations = pd.read_csv(OUT_DIR / "annotations_fixed.csv", encoding="utf-8-sig")
    groups = pd.read_csv(OUT_DIR / "image_groups.csv", encoding="utf-8-sig")
    manifest = pd.read_csv(OUT_DIR / "split_manifest.csv", encoding="utf-8-sig")
    previous_manifest_path = OUT_DIR / "classification_manifest.csv"
    if previous_manifest_path.is_file():
        previous_manifest = pd.read_csv(previous_manifest_path, encoding="utf-8-sig")
        for path_text in previous_manifest["crop_path"].dropna():
            path = Path(path_text)
            if path.is_file() and CLASSIFICATION_DIR in path.parents:
                path.unlink()
    class_names = read_class_names(CLASS_NAMES_VI_PATH)
    group_by_name = groups.set_index("filename")["group_id"].to_dict()
    split_by_name = manifest.set_index("filename")["split"].to_dict()
    non_tiny = annotations[
        (~annotations["is_tiny"].astype(bool))
        & (annotations["bbox_w"] >= MIN_CROP_PX)
        & (annotations["bbox_h"] >= MIN_CROP_PX)
    ].copy()
    non_tiny = non_tiny.sort_values(["filename", "class_id", "xmin", "ymin", "xmax", "ymax"])
    non_tiny["bbox_idx"] = non_tiny.groupby("filename").cumcount()

    rejected = annotations[~annotations.index.isin(non_tiny.index)]
    rejected.to_csv(
        OUT_DIR / "classification_rejected_boxes.csv",
        index=False, encoding="utf-8-sig",
    )

    records = []
    feature_rows: dict[str, list[np.ndarray]] = {
        split: [] for split in ("train", "val", "test")
    }
    feature_labels: dict[str, list[int]] = {
        split: [] for split in ("train", "val", "test")
    }
    failures = []

    for row in tqdm(non_tiny.itertuples(index=False), total=len(non_tiny), desc="Tạo crop"):
        source = RAW_DIR / "images" / row.filename
        split = split_by_name.get(row.filename)
        if split not in feature_rows:
            failures.append({"filename": row.filename, "error": f"Split không hợp lệ: {split}"})
            continue
        try:
            if not 0 <= int(row.class_id) < len(class_names):
                raise ValueError(f"class_id ngoài phạm vi: {row.class_id}")
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cv2.imread trả về None")
            bbox = pd.Series({
                "xmin": row.xmin, "ymin": row.ymin,
                "xmax": row.xmax, "ymax": row.ymax,
            })
            crop, crop_width, crop_height = square_crop(image, bbox)
            for size in CROP_SIZES:
                resized, was_upscaled = resize_crop(crop, size)
                output_dir = CLASSIFICATION_DIR / str(size) / split / f"{int(row.class_id):02d}"
                output_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{Path(row.filename).stem}_{int(row.bbox_idx):02d}.png"
                crop_path = output_dir / filename
                if not cv2.imwrite(str(crop_path), resized):
                    raise OSError(f"Không ghi được crop: {crop_path}")
                records.append({
                    "crop_path": str(crop_path.resolve()),
                    "split": split,
                    "class_id": int(row.class_id),
                    "source_image": row.filename,
                    "group_id": group_by_name[row.filename],
                    "bbox": json.dumps(
                        [row.xmin, row.ymin, row.xmax, row.ymax],
                        ensure_ascii=False,
                    ),
                    "orig_w": int(row.img_w),
                    "orig_h": int(row.img_h),
                    "crop_w": int(crop_width),
                    "crop_h": int(crop_height),
                    "was_upscaled": bool(was_upscaled),
                })
                if size == 64:
                    feature_rows[split].append(hog_descriptor(resized, args.hsv_hist))
                    feature_labels[split].append(int(row.class_id))
        except Exception as exc:
            failures.append({"filename": row.filename, "error": str(exc)})
            LOGGER.error(
                "Không tạo được crop cho %s bbox=%d: %s",
                row.filename, row.bbox_idx, exc,
            )

    crop_manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    crop_manifest.to_csv(
        OUT_DIR / "classification_manifest.csv",
        index=False, encoding="utf-8-sig",
    )
    if failures:
        pd.DataFrame(failures).to_csv(
            OUT_DIR / "classification_errors.csv", index=False, encoding="utf-8-sig"
        )
    else:
        (OUT_DIR / "classification_errors.csv").unlink(missing_ok=True)

    for split in ("train", "val", "test"):
        np.save(
            CLASSIFICATION_DIR / "64" / f"X_{split}.npy",
            np.asarray(feature_rows[split], dtype=np.float32),
        )
        np.save(
            CLASSIFICATION_DIR / "64" / f"y_{split}.npy",
            np.asarray(feature_labels[split], dtype=np.int64),
        )
    (CLASSIFICATION_DIR / "64" / "hog_config.json").write_text(
        json.dumps(
            {
                "orientations": 9,
                "pixels_per_cell": [8, 8],
                "cells_per_block": [2, 2],
                "block_norm": "L2-Hys",
                "hsv_histogram": args.hsv_hist,
                "hsv_hist_bins": list(HSV_HIST_BINS) if args.hsv_hist else None,
            },
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )

    expected_pngs = sum(
        1 for size in CROP_SIZES
        for path in (CLASSIFICATION_DIR / str(size)).rglob("*.png")
    )
    assert expected_pngs == len(crop_manifest), (
        f"Manifest có {len(crop_manifest)} crop, trên ổ đĩa có {expected_pngs} PNG."
    )
    LOGGER.info(
        "Classification hoàn tất: %d bbox crop, %d nhỏ/bị loại, %d lỗi.",
        len(crop_manifest) // max(len(CROP_SIZES), 1), len(rejected), len(failures),
    )
    LOGGER.info(
        "HOG-64 feature shape: %s; HSV histogram: %s.",
        {split: np.asarray(feature_rows[split]).shape for split in feature_rows},
        args.hsv_hist,
    )


if __name__ == "__main__":
    main()

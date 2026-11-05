"""Cấu hình và tiện ích dùng chung cho pipeline xử lý ảnh truyền thống."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
RAW_IMAGES_DIR = DATASET_DIR / "raw" / "images"
STAGE1_DIR = PROJECT_ROOT / "outputs" / "stage1"
STAGE3_DIR = PROJECT_ROOT / "stage3"
OUTPUT_DIR = STAGE3_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
FP_DIR = OUTPUT_DIR / "fp_analysis"
HOG_DIR = STAGE3_DIR / "hog"
SEED = 42
PROC_WIDTH = 960
MIN_BOX_SIDE = 8
SIZE_BINS = (0, 16, 32, 64, float("inf"))
BRIGHT_BINS = (0, 80, 150, 255)
IOU_MATCH = (0.3, 0.5)
TEST_SPLIT = "test"
DEFAULT_HSV_THRESHOLDS = {
    "red": {"h_ranges": [[0, 10], [160, 180]], "s_min": 70, "v_min": 50},
    "blue": {"h_ranges": [[100, 130]], "s_min": 70, "v_min": 50},
    "yellow": {"h_ranges": [[15, 35]], "s_min": 70, "v_min": 50},
}
BRIGHTNESS_ADAPTATION = {
    "dark": {"max_mean_brightness": 80, "s_min_delta": -10, "v_min_delta": -15},
    "normal": {"min_mean_brightness": 80, "max_mean_brightness": 150, "s_min_delta": 0, "v_min_delta": 0},
    "bright": {"min_mean_brightness": 150, "s_min_delta": 5, "v_min_delta": 10},
}
HOG_DEFAULT = {
    "orientations": 9,
    "pixels_per_cell": [8, 8],
    "cells_per_block": [2, 2],
    "block_norm": "L2-Hys",
    "input_type": "gray",
}


def parse_args(description: str) -> argparse.Namespace:
    """Tạo các cờ CLI dùng chung cho từng bước Stage 3."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--force", action="store_true", help="Tạo lại các đầu ra của bước này.")
    parser.add_argument("--max_images", type=int, default=None, help="Giới hạn tổng số ảnh train/val.")
    parser.add_argument("--final", action="store_true", help="Cho phép đọc test đúng một lần ở cuối.")
    parser.add_argument("--export_negatives", action="store_true", help="Xuất crop hard-negative từ train.")
    args = parser.parse_args()
    if args.max_images is not None and args.max_images < 2:
        parser.error("--max_images phải >= 2 để có train và val.")
    return args


def setup_logging(name: str) -> logging.Logger:
    """Thiết lập log UTF-8 riêng cho từng bước."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"stage3.{name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(OUTPUT_DIR / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def seed_everything() -> None:
    """Đặt seed cố định để lấy mẫu và huấn luyện có thể lặp lại."""
    random.seed(SEED)
    np.random.seed(SEED)


def guard_split_access(split: str, final: bool, logger: logging.Logger) -> None:
    """Ngăn truy cập test khi chưa chốt cấu hình, đồng thời ghi dấu lần truy cập."""
    if split == TEST_SPLIT:
        if not final:
            raise RuntimeError("Không được đọc tập test nếu thiếu cờ --final.")
        logger.warning("TEST_ACCESS | split=test | final=true | stage3 final evaluation")


def load_inputs() -> tuple:
    """Đọc metadata và các hàng train/val; không nạp nhãn hoặc crop của test."""
    paths = {
        "split": PROCESSED_DIR / "split_manifest.csv",
        "annotations": PROCESSED_DIR / "annotations_fixed.csv",
        "classification": PROCESSED_DIR / "classification_manifest.csv",
        "metadata": STAGE1_DIR / "image_metadata.csv",
        "mapping": DATASET_DIR / "class_mapping.csv",
        "codes": DATASET_DIR / "raw" / "classes.txt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu đầu vào Stage 3:\n" + "\n".join(missing))
    split = pd.read_csv(paths["split"], encoding="utf-8-sig")
    allowed = set(split.loc[split["split"].isin(["train", "val"]), "filename"])

    def read_allowed(path: Path, key: str):
        pieces = []
        for chunk in pd.read_csv(path, encoding="utf-8-sig", chunksize=50000):
            if key in chunk:
                pieces.append(chunk[chunk[key].isin(allowed)])
        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()

    annotations = read_allowed(paths["annotations"], "filename")
    classification = read_allowed(paths["classification"], "source_image")
    metadata = read_allowed(paths["metadata"], "filename")
    mapping = pd.read_csv(
        paths["mapping"], encoding="utf-8-sig",
        usecols=lambda column: column in {"class_id", "name_vi", "name_en", "is_rare"},
    )
    codes = paths["codes"].read_text(encoding="utf-8-sig").splitlines()
    return split, annotations, classification, metadata, mapping, [v.strip() for v in codes]


def load_final_test_inputs(final: bool, logger: logging.Logger) -> tuple:
    """Nạp riêng dữ liệu test sau khi đã chốt cấu hình validation."""
    guard_split_access("test", final, logger)
    split_path = PROCESSED_DIR / "split_manifest.csv"
    split = pd.read_csv(split_path, encoding="utf-8-sig")
    test_names = set(split.loc[split["split"] == "test", "filename"])
    if not test_names:
        raise RuntimeError("Không tìm thấy ảnh thuộc test.")
    logger.warning("TEST_ACCESS | split=test | final=true | n_images=%d", len(test_names))

    def read_test(path: Path, key: str):
        pieces = []
        for chunk in pd.read_csv(path, encoding="utf-8-sig", chunksize=50000):
            if key in chunk:
                pieces.append(chunk[chunk[key].isin(test_names)])
        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()

    return (
        split[split["split"] == "test"].copy(),
        read_test(PROCESSED_DIR / "annotations_fixed.csv", "filename"),
        read_test(PROCESSED_DIR / "classification_manifest.csv", "source_image"),
        read_test(STAGE1_DIR / "image_metadata.csv", "filename"),
    )


def select_train_val(
    split_manifest,
    max_images: int | None,
    *,
    include_test: bool = False,
):
    """Chọn tối đa N ảnh, chia giới hạn gần 70/30 giữa train và val."""
    import pandas as pd

    selected_splits = ["train", "val"]
    if include_test:
        selected_splits.append("test")
    frames = []
    for split_name in selected_splits:
        if split_name == "test":
            frames.append(split_manifest[split_manifest["split"] == split_name].copy())
        else:
            frames.append(split_manifest[split_manifest["split"] == split_name].copy())
    available = pd.concat(frames, ignore_index=True)
    if max_images is None or len(available) <= max_images:
        return available

    train_count = max(1, round(max_images * 0.7))
    val_count = max_images - train_count
    chosen = []
    for split_name, count in (("train", train_count), ("val", val_count)):
        candidates = split_manifest[split_manifest["split"] == split_name]
        if count <= 0 or candidates.empty:
            continue
        candidates = candidates.sample(frac=1, random_state=SEED).sort_values(
            ["group_id", "filename"], kind="stable"
        )
        chosen_groups = candidates.drop_duplicates("group_id").head(count)
        if len(chosen_groups) < count:
            remaining = candidates[~candidates["filename"].isin(chosen_groups["filename"])]
            chosen_groups = pd.concat([chosen_groups, remaining.head(count - len(chosen_groups))])
        chosen.append(chosen_groups)
    return pd.concat(chosen, ignore_index=True).sort_values(
        ["split", "filename"], kind="stable"
    ).reset_index(drop=True)


def selected_rows_for_split(
    selected_manifest, split: str, final: bool, logger: logging.Logger
):
    """Lấy các ảnh của split; test luôn đi qua cổng --final."""
    guard_split_access(split, final, logger)
    return selected_manifest[selected_manifest["split"] == split].copy()


def image_path(filename: str) -> Path:
    """Ghép basename từ manifest với kho ảnh thô hiện tại."""
    return RAW_IMAGES_DIR / Path(str(filename)).name

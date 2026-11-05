"""Cấu hình và tiện ích dùng chung cho pipeline tiền xử lý."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path, PureWindowsPath

import numpy as np

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(
    os.environ.get("TRAFFIC_SIGN_RAW_DIR", PROJECT_ROOT / "dataset" / "raw")
).expanduser().resolve()
STAGE1_DIR = Path(
    os.environ.get("TRAFFIC_SIGN_STAGE1_DIR", PROJECT_ROOT / "outputs" / "stage1")
).expanduser().resolve()
OUT_DIR = Path(
    os.environ.get("TRAFFIC_SIGN_OUT_DIR", PROJECT_ROOT / "dataset" / "processed")
).expanduser().resolve()

SEED = 42
PHASH_HAMMING_MAX = 6
TEMPORAL_GAP_MAX = 3
TEMPORAL_HAMMING_MAX = 14
SPLIT_RATIOS = (0.70, 0.15, 0.15)
N_SEED_TRIALS = 50
MIN_CROP_PX = 10
CROP_PAD_RATIO = 0.10
CROP_SIZES = (64, 128)
AUG_TARGET_PER_CLASS = 150
AUG_MAX_MULT = 8
RARE_CLASS_THRESHOLD = 30
DET_MAX_SIDE = None
HSV_HIST_BINS = (8, 8, 8)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

ANNOTATIONS_PATH = STAGE1_DIR / "annotations_clean.csv"
IMAGE_METADATA_PATH = STAGE1_DIR / "image_metadata.csv"
DUPLICATE_GROUPS_PATH = STAGE1_DIR / "duplicate_groups.csv"
CLASS_STATS_PATH = STAGE1_DIR / "class_stats.csv"
CLASS_NAMES_VI_PATH = RAW_DIR / "classes_vie.txt"
CLASS_NAMES_EN_PATH = RAW_DIR / "classes_en.txt"
CLASS_NAMES_PATH = RAW_DIR / "classes.txt"


def filename_from_old_path(value: object) -> str:
    """Lấy basename cả với đường dẫn Windows cũ và đường dẫn tương đối."""
    text = str(value).strip()
    return PureWindowsPath(text).name or Path(text).name


def parse_args(description: str, *, hsv_hist: bool = False) -> argparse.Namespace:
    """Tạo CLI thống nhất; cờ force chỉ tác động lên artifact của từng stage."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ghi đè artifact do stage này tạo; không xóa dữ liệu nguồn.",
    )
    if hsv_hist:
        parser.add_argument(
            "--hsv_hist",
            action="store_true",
            help="Ghép histogram HSV vào vector HOG cho đặc trưng SVC.",
        )
    return parser.parse_args()


def setup_logging(name: str) -> logging.Logger:
    """Ghi log UTF-8 ra file và đồng thời hiển thị trên terminal."""
    log_dir = OUT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"stage2.{name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def seed_everything(seed: int = SEED) -> None:
    """Đặt seed cho các thao tác ngẫu nhiên dùng trong pipeline."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_inputs() -> None:
    """Kiểm tra các đầu vào Stage 1 và dữ liệu ảnh."""
    required = [
        RAW_DIR / "images",
        RAW_DIR / "labels",
        ANNOTATIONS_PATH,
        IMAGE_METADATA_PATH,
        CLASS_NAMES_VI_PATH,
        CLASS_NAMES_EN_PATH,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Thiếu đầu vào Stage 2:\n{paths}")


def read_class_names(path: Path) -> list[str]:
    """Đọc danh sách lớp UTF-8, loại dòng trống nhưng giữ nguyên thứ tự ID."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def markdown_table(frame, *, index: bool = False) -> str:
    """Chuyển DataFrame thành bảng Markdown mà không cần phụ thuộc tabulate."""
    if frame.empty:
        return "_Không có dữ liệu._"
    values = frame.copy()
    if index:
        values.insert(0, "index", values.index)
    values = values.fillna("").astype(str).apply(
        lambda column: column.str.replace("|", r"\|", regex=False)
    )
    headers = [str(column) for column in values.columns]
    rows = values.values.tolist()
    return "\n".join(
        ["| " + " | ".join(headers) + " |",
         "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows]
    )

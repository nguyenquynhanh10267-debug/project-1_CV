"""Chạy các bước Stage 3 theo thứ tự và kiểm tra đầu ra quan trọng."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import (
    HOG_DIR, OUTPUT_DIR, PROCESSED_DIR, STAGE3_DIR,
    image_path, load_inputs, setup_logging,
)
from cv_ops import find_candidates, resize_for_processing

LOGGER = setup_logging("run_all")
STEPS = [
    "01_color_analysis.py",
    "02_pipeline_demo.py",
    "03_shape_analysis.py",
    "04_candidate_detector.py",
    "05_hog_features.py",
    "06_report.py",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Tạo lại đầu ra.")
    parser.add_argument("--max_images", type=int, default=None, help="Giới hạn tổng số ảnh train/val.")
    parser.add_argument("--final", action="store_true", help="Chạy đánh giá test cuối cùng sau khi chốt cấu hình.")
    parser.add_argument("--export_negatives", action="store_true", help="Xuất crop hard-negative train.")
    return parser.parse_args()


def _check_features(final):
    splits = ("train", "train_aug", "val", "test") if final else ("train", "train_aug", "val")
    for split_name in splits:
        x_path = HOG_DIR / f"X_{split_name}.npy"
        y_path = HOG_DIR / f"y_{split_name}.npy"
        manifest_path = HOG_DIR / f"manifest_{split_name}.csv"
        if not (x_path.is_file() and y_path.is_file() and manifest_path.is_file()):
            raise AssertionError(f"Thiếu HOG artifact cho {split_name}")
        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
        if len(X) != len(y) or len(X) != len(manifest):
            raise AssertionError(f"Số hàng HOG không khớp manifest: {split_name}")
    if not final and (HOG_DIR / "X_test.npy").exists():
        raise AssertionError("Có đặc trưng test khi thiếu --final.")

def _check_proposal_coordinates(final=False):
    _, _, _, metadata, _, _ = load_inputs()
    dimensions = metadata.set_index("filename")[["width", "height"]].to_dict("index")
    for split_name in ("train", "val", "test"):
        path = OUTPUT_DIR / f"proposals_{split_name}.csv"
        if not path.is_file():
            if split_name == "test" and not final:
                continue
            raise AssertionError(f"Thiếu proposals_{split_name}.csv")
        if split_name == "test":
            if not final:
                raise AssertionError("Tìm thấy proposal test nhưng run_all không có --final.")
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig")
        for row in frame.itertuples(index=False):
            info = dimensions.get(row.filename)
            if info is None:
                raise AssertionError(f"Thiếu kích thước gốc cho {row.filename}")
            if row.x < 0 or row.y < 0 or row.x + row.w > info["width"] + 1 or row.y + row.h > info["height"] + 1:
                raise AssertionError(f"Proposal ngoài ảnh gốc: {row.filename}")


def _check_coordinate_scaling(thresholds, config):
    split, _, _, metadata, _, _ = load_inputs()
    eligible = set(split.loc[split["split"].isin(["train", "val"]), "filename"])
    details = []
    detector_config = {key: value for key, value in config.items() if key != "adaptive_brightness"}
    for expected_width, expected_height in ((1920, 1080), (960, 540)):
        candidates = metadata[
            metadata["filename"].isin(eligible)
            & (metadata["width"] == expected_width)
            & (metadata["height"] == expected_height)
        ].sort_values("filename")
        if candidates.empty:
            raise AssertionError(f"Không tìm thấy ảnh train/val {expected_width}x{expected_height} để kiểm tra scale.")
        filename = candidates.iloc[0]["filename"]
        image = cv2.imread(str(image_path(filename)), cv2.IMREAD_COLOR)
        if image is None:
            raise AssertionError(f"Không đọc được ảnh kiểm tra scale {filename}")
        processed, scale = resize_for_processing(image)
        proposal_rows = find_candidates(processed, thresholds, **detector_config)
        mapped = []
        for proposal in proposal_rows:
            original = {
                key: int(round(proposal[key] / scale)) if scale < 1 else proposal[key]
                for key in ("x", "y", "w", "h")
            }
            if original["x"] < 0 or original["y"] < 0:
                raise AssertionError(f"Tọa độ âm sau khi hoàn nguyên scale: {filename}")
            if original["x"] + original["w"] > image.shape[1] + 1 or original["y"] + original["h"] > image.shape[0] + 1:
                raise AssertionError(f"Proposal vượt ảnh sau khi hoàn nguyên scale: {filename}")
            mapped.append(original)
        details.append({
            "filename": filename, "original_width": image.shape[1],
            "original_height": image.shape[0], "processing_scale": scale,
            "n_candidates": len(mapped), "coordinates_in_original_space": True,
        })
    path = OUTPUT_DIR / "coordinate_scale_check.json"
    path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    return details


def main():
    args = parse_args()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    started_clock = time.perf_counter()
    if args.max_images is not None and args.max_images < 2:
        raise ValueError("--max_images phải >= 2.")
    command_args = []
    if args.force:
        command_args.append("--force")
    if args.max_images is not None:
        command_args.extend(["--max_images", str(args.max_images)])
    if args.final:
        command_args.append("--final")
    if args.export_negatives:
        command_args.append("--export_negatives")

    for step in STEPS:
        command = [sys.executable, str(STAGE3_DIR / step), *command_args]
        LOGGER.info("Chạy bước: %s", step)
        subprocess.run(command, cwd=STAGE3_DIR.parent, check=True)

    threshold_doc = __import__("yaml").safe_load(
        (OUTPUT_DIR / "thresholds.yaml").read_text(encoding="utf-8")
    )
    if threshold_doc.get("source_split") != "train":
        raise AssertionError("thresholds.yaml phải được tạo từ train.")
    thresholds = threshold_doc["thresholds"]
    config = json.loads((OUTPUT_DIR / "candidate_config_selected.json").read_text(encoding="utf-8"))["config"]
    _check_features(args.final)
    _check_proposal_coordinates(args.final)
    scale_results = _check_coordinate_scaling(thresholds, config)
    if not args.final:
        if (OUTPUT_DIR / "proposals_test.csv").exists() or (HOG_DIR / "X_test.npy").exists():
            raise AssertionError("Test bị truy cập khi thiếu --final.")
    summary = {
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_seconds": round(time.perf_counter() - started_clock, 2),
        "max_images": args.max_images,
        "final_test_run": bool(args.final),
        "test_accessed": bool(args.final),
        "proposal_rows": {
            split_name: (
                len(pd.read_csv(OUTPUT_DIR / f"proposals_{split_name}.csv", encoding="utf-8-sig"))
                if (OUTPUT_DIR / f"proposals_{split_name}.csv").is_file() else 0
            )
            for split_name in (("train", "val", "test") if args.final else ("train", "val"))
        },
        "hog_rows": {
            split_name: len(pd.read_csv(HOG_DIR / f"manifest_{split_name}.csv", encoding="utf-8-sig"))
            for split_name in (("train", "train_aug", "val", "test") if args.final else ("train", "train_aug", "val"))
        },
        "coordinate_scale_checks": scale_results,
    }
    (OUTPUT_DIR / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOGGER.info(
        "Stage 3 hoàn tất: HOG manifests khớp; proposal nằm trong ảnh gốc; scale checks=%s; test_access=%s.",
        scale_results, args.final,
    )
    print("Stage 3: PASS — đầu ra nhất quán, tọa độ gốc hợp lệ; test không được truy cập." if not args.final else "Stage 3: PASS — test được đánh giá ở bước cuối.")


if __name__ == "__main__":
    main()

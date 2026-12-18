"""Build data/processed/clean_v2_aug/ using principled Q1/Q2 class tiering,
Roboflow Full-HD targeted merging, MD5 + pHash anti-leakage, and controlled
offline augmentation (no horizontal flip).

Usage:
    python scripts/yolo/build_clean_v2_aug.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
CLEAN_V1_IMAGES = ROOT / "data" / "processed" / "clean_v1" / "detection" / "images"
CLEAN_V1_LABELS = ROOT / "data" / "processed" / "clean_v2_yolo" / "detection" / "labels"
ROBOFLOW_DIR = ROOT / "data" / "raw" / "roboflow_59"
YOLO_VAL_CSV = ROOT / "reports" / "comparison" / "yolo_clean_val_per_class.csv"
RTDETR_VAL_CSV = ROOT / "reports" / "comparison" / "rtdetr_clean_val_per_class.csv"
CLEAN_V1_YAML = ROOT / "configs" / "yolo" / "clean_v1" / "data.yaml"

OUT_DIR = ROOT / "data" / "processed" / "clean_v2_aug"
CFG_DIR = ROOT / "configs" / "yolo" / "clean_v2_aug"

SEED = 42
MIN_BOX_PX_AT_640 = 6.0
PHASH_HAMMING_THRESHOLD = 8
TIER2_ADDED_BBOX_CAP = 100
OFFLINE_COPIES_PER_IMAGE = 2  # 1 original + 2 offline copies = max 3x
OFFLINE_CAP_PER_CLASS = 80

# Exact 1-to-1 QCVN 41:2019 -> clean_v1 (52 classes) mapping.
# Ambiguous or merged classes (e.g. P.127 merged speed limits) are intentionally omitted.
ROBOFLOW_TO_CLEAN52: dict[str, int] = {
    "W.224": 0,    # Đường người đi bộ cắt ngang
    "W.205b": 1,   # Đường giao nhau (ngã ba bên phải)
    "P.102": 2,    # Cấm đi ngược chiều
    "R.302a": 3,   # Phải đi vòng sang bên phải
    "W.205a": 4,   # Giao nhau với đường đồng cấp
    "W.207a": 5,   # Giao nhau với đường không ưu tiên
    "W.201a": 6,   # Chỗ ngoặt nguy hiểm vòng bên trái
    "P.123a": 7,   # Cấm rẽ trái
    "R.434": 8,    # Bến xe buýt
    "R.303": 9,    # Nơi giao nhau chạy theo vòng xuyến
    "P.130": 10,   # Cấm dừng và đỗ xe
    "R.409": 11,   # Chỗ quay xe
    "W.245a": 13,  # Đi chậm
    "P.106a": 14,  # Cấm xe tải
    "W.203c": 15,  # Đường bị thu hẹp về phía phải
    "P.117": 16,   # Giới hạn chiều cao
    "P.124a": 17,  # Cấm quay đầu
    "P.107a": 18,  # Cấm ô tô khách và ô tô tải
    "P.103a": 20,  # Cấm ô tô
    "W.203b": 21,  # Đường bị thu hẹp về phía trái
    "W.221b": 22,  # Gồ giảm tốc phía trước
    "W.225": 27,   # Trẻ em
    "P.104": 29,   # Cấm mô tô và xe máy
    "P.123b": 32,  # Cấm rẽ phải
    "W.202b": 33,  # Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải
    "W.233": 44,   # Nguy hiểm khác
    "R.407a": 45,  # Đường một chiều
    "P.131a": 46,  # Cấm đỗ xe
    "P.124b": 47,  # Cấm ô tô quay đầu xe (được rẽ trái)
    "W.210": 48,   # Giao nhau với đường sắt có rào chắn
    "P.124c": 49,  # Cấm rẽ trái và quay đầu xe
    "W.201b": 50,  # Chỗ ngoặt nguy hiểm vòng bên phải
}


def compute_tiers() -> tuple[pd.DataFrame, float, float]:
    """Compute exact Q1/Q2 thresholds and assign all 52 classes to Tier 1/2/3."""
    y = pd.read_csv(YOLO_VAL_CSV)
    r = pd.read_csv(RTDETR_VAL_CSV)
    df = y[["class_id", "name_vi", "gt_count", "f1"]].merge(
        r[["class_id", "f1"]], on="class_id", suffixes=("_yolo", "_rtdetr")
    )
    df["f1_mean"] = df[["f1_yolo", "f1_rtdetr"]].mean(axis=1, skipna=False)
    valid_f1 = df["f1_mean"].dropna()
    q1 = float(valid_f1.quantile(0.25))
    q2 = float(valid_f1.quantile(0.50))

    def _assign_tier(val: float) -> str:
        if pd.isna(val) or val < q1:
            return "Tier1_High"
        if val < q2:
            return "Tier2_Medium"
        return "Tier3_Standard"

    df["tier"] = df["f1_mean"].apply(_assign_tier)
    return df, q1, q2


def compute_phash64(bgr: np.ndarray) -> int:
    """Compute 64-bit DCT perceptual hash for an image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].flatten()
    ac = low_freq[1:]  # exclude DC term
    med = float(np.median(ac))
    bits = (low_freq > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def parse_yolo_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        xc, yc, w, h = map(float, parts[1:5])
        rows.append((cid, xc, yc, w, h))
    return rows


def is_valid_bbox(xc: float, yc: float, w: float, h: float) -> bool:
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return False
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
        return False
    x1, y1 = xc - w / 2.0, yc - h / 2.0
    x2, y2 = xc + w / 2.0, yc + h / 2.0
    if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
        return False
    if w * 640.0 < MIN_BOX_PX_AT_640 or h * 640.0 < MIN_BOX_PX_AT_640:
        return False
    return True


def write_yolo_label(path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    lines = [
        f"{cid} {min(max(xc, 0.0), 1.0):.6f} {min(max(yc, 0.0), 1.0):.6f} "
        f"{min(max(w, 0.0), 1.0):.6f} {min(max(h, 0.0), 1.0):.6f}"
        for cid, xc, yc, w, h in rows
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def apply_photometric_blur(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Safe brightness/contrast shift + light motion blur (no flipping)."""
    alpha = rng.uniform(0.86, 1.14)
    beta = rng.uniform(-16.0, 16.0)
    out = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    k = rng.choice([3, 5])
    kernel = np.zeros((k, k), dtype=np.float32)
    if rng.random() < 0.5:
        kernel[k // 2, :] = 1.0 / k
    else:
        kernel[:, k // 2] = 1.0 / k
    return cv2.filter2D(out, -1, kernel)


def apply_small_rotation(
    bgr: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    angle_deg: float,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Rotate image by <= +-7 deg and recompute axis-aligned YOLO bboxes."""
    h_img, w_img = bgr.shape[:2]
    cx, cy = w_img / 2.0, h_img / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rot = cv2.warpAffine(bgr, mat, (w_img, h_img), borderMode=cv2.BORDER_REFLECT_101)

    new_boxes: list[tuple[int, float, float, float, float]] = []
    for cid, xc, yc, bw, bh in boxes:
        x1 = (xc - bw / 2.0) * w_img
        y1 = (yc - bh / 2.0) * h_img
        x2 = (xc + bw / 2.0) * w_img
        y2 = (yc + bh / 2.0) * h_img
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]])
        transformed = (mat @ corners.T).T
        nx1 = max(0.0, float(transformed[:, 0].min()))
        ny1 = max(0.0, float(transformed[:, 1].min()))
        nx2 = min(float(w_img), float(transformed[:, 0].max()))
        ny2 = min(float(h_img), float(transformed[:, 1].max()))
        nw = (nx2 - nx1) / w_img
        nh = (ny2 - ny1) / h_img
        nxc = ((nx1 + nx2) / 2.0) / w_img
        nyc = ((ny1 + ny2) / 2.0) / h_img
        if is_valid_bbox(nxc, nyc, nw, nh):
            new_boxes.append((cid, nxc, nyc, nw, nh))
    return rot, new_boxes


def main() -> None:
    rng = random.Random(SEED)
    tiers_df, q1, q2 = compute_tiers()
    tier1_ids = set(tiers_df.loc[tiers_df["tier"] == "Tier1_High", "class_id"].astype(int))
    tier2_ids = set(tiers_df.loc[tiers_df["tier"] == "Tier2_Medium", "class_id"].astype(int))
    target_ids = tier1_ids | tier2_ids

    print(f"Exact Q1={q1:.6f}, Exact Q2 (Median)={q2:.6f}")
    print(f"Tier 1 ({len(tier1_ids)} classes): {sorted(tier1_ids)}")
    print(f"Tier 2 ({len(tier2_ids)} classes): {sorted(tier2_ids)}")

    # Reset output directory cleanly
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean_v1 train & val untouched, and index val MD5 + pHash
    val_md5s: set[str] = set()
    val_phashes: list[int] = []
    v1_counts: dict[str, Counter[int]] = {"train": Counter(), "val": Counter()}

    for split in ("train", "val"):
        img_dir = CLEAN_V1_IMAGES / split
        lbl_dir = CLEAN_V1_LABELS / split
        for img_path in sorted(img_dir.glob("*.*")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(img_path, OUT_DIR / "images" / split / img_path.name)
            if lbl_path.is_file():
                shutil.copy2(lbl_path, OUT_DIR / "labels" / split / lbl_path.name)
                for cid, *_ in parse_yolo_label(lbl_path):
                    v1_counts[split][cid] += 1
            else:
                (OUT_DIR / "labels" / split / f"{img_path.stem}.txt").write_text("", encoding="utf-8")

            if split == "val":
                raw_bytes = img_path.read_bytes()
                val_md5s.add(hashlib.md5(raw_bytes).hexdigest())
                bgr = cv2.imread(str(img_path))
                if bgr is not None:
                    val_phashes.append(compute_phash64(bgr))

    # 2. Filter & map roboflow_59 into train
    rf_cfg = yaml.safe_load((ROBOFLOW_DIR / "data.yaml").read_text(encoding="utf-8"))
    rf_names: list[str] = rf_cfg["names"]

    rf_stats = Counter()
    rf_added_boxes: Counter[int] = Counter()
    rf_added_imgs = 0

    for rf_split in ("train", "valid", "test"):
        rf_img_dir = ROBOFLOW_DIR / rf_split / "images"
        rf_lbl_dir = ROBOFLOW_DIR / rf_split / "labels"
        if not rf_img_dir.is_dir():
            continue
        for img_path in sorted(rf_img_dir.glob("*.*")):
            lbl_path = rf_lbl_dir / f"{img_path.stem}.txt"
            raw_rows = parse_yolo_label(lbl_path)
            if not raw_rows:
                rf_stats["skipped_empty"] += 1
                continue

            mapped_rows: list[tuple[int, float, float, float, float]] = []
            unmapped_or_bad = False
            for rf_cid, xc, yc, w, h in raw_rows:
                qcvn_name = rf_names[rf_cid]
                if qcvn_name not in ROBOFLOW_TO_CLEAN52:
                    unmapped_or_bad = True
                    break
                if not is_valid_bbox(xc, yc, w, h):
                    unmapped_or_bad = True
                    break
                mapped_rows.append((ROBOFLOW_TO_CLEAN52[qcvn_name], xc, yc, w, h))

            if unmapped_or_bad:
                rf_stats["skipped_unmapped_or_bad_bbox"] += 1
                continue

            img_classes = {r[0] for r in mapped_rows}
            has_tier1 = bool(img_classes & tier1_ids)
            has_tier2 = bool(img_classes & tier2_ids)
            if not (has_tier1 or has_tier2):
                rf_stats["skipped_tier3_only"] += 1
                continue

            if not has_tier1:
                # Tier 2 only: admit only if at least one Tier 2 class is still under cap
                tier2_in_img = img_classes & tier2_ids
                if all(rf_added_boxes[c] >= TIER2_ADDED_BBOX_CAP for c in tier2_in_img):
                    rf_stats["skipped_tier2_cap"] += 1
                    continue

            # Anti-leakage check against clean_v1 val (MD5 + pHash)
            raw_bytes = img_path.read_bytes()
            md5_hex = hashlib.md5(raw_bytes).hexdigest()
            if md5_hex in val_md5s:
                rf_stats["skipped_md5_leakage"] += 1
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                rf_stats["skipped_corrupt"] += 1
                continue
            ph = compute_phash64(bgr)
            if any(hamming64(ph, vph) <= PHASH_HAMMING_THRESHOLD for vph in val_phashes):
                rf_stats["skipped_phash_leakage"] += 1
                continue

            # Accept into clean_v2_aug/train
            out_stem = f"rf_{rf_split}_{rf_added_imgs:04d}"
            shutil.copy2(img_path, OUT_DIR / "images" / "train" / f"{out_stem}{img_path.suffix.lower()}")
            write_yolo_label(OUT_DIR / "labels" / "train" / f"{out_stem}.txt", mapped_rows)
            rf_added_imgs += 1
            for cid, *_ in mapped_rows:
                rf_added_boxes[cid] += 1

    # 3. Controlled Offline Augmentation (max 2x extra = 3x total) for uncovered Tier 1 & Tier 2 classes
    uncovered_targets = {c for c in target_ids if rf_added_boxes[c] == 0}
    print(f"Uncovered Tier 1/2 classes for offline aug ({len(uncovered_targets)}): {sorted(uncovered_targets)}")

    offline_added_boxes: Counter[int] = Counter()
    offline_added_imgs = 0
    for img_path in sorted((CLEAN_V1_IMAGES / "train").glob("*.*")):
        lbl_path = CLEAN_V1_LABELS / "train" / f"{img_path.stem}.txt"
        rows = parse_yolo_label(lbl_path)
        if not rows:
            continue
        img_classes = {r[0] for r in rows}
        hit_uncovered = img_classes & uncovered_targets
        if not hit_uncovered:
            continue
        if all(offline_added_boxes[c] >= OFFLINE_CAP_PER_CLASS for c in hit_uncovered):
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        # Copy 1: photometric + light motion blur
        aug1 = apply_photometric_blur(bgr, rng)
        stem1 = f"{img_path.stem}_aug_photo"
        cv2.imwrite(str(OUT_DIR / "images" / "train" / f"{stem1}.jpg"), aug1)
        write_yolo_label(OUT_DIR / "labels" / "train" / f"{stem1}.txt", rows)
        offline_added_imgs += 1
        for cid, *_ in rows:
            offline_added_boxes[cid] += 1

        # Copy 2: small safe rotation (<= +-7 deg, avoiding near-0)
        if OFFLINE_COPIES_PER_IMAGE >= 2:
            angle = rng.choice([-1, 1]) * rng.uniform(2.5, 7.0)
            aug2, rows2 = apply_small_rotation(bgr, rows, angle)
            if rows2:
                stem2 = f"{img_path.stem}_aug_rot"
                cv2.imwrite(str(OUT_DIR / "images" / "train" / f"{stem2}.jpg"), aug2)
                write_yolo_label(OUT_DIR / "labels" / "train" / f"{stem2}.txt", rows2)
                offline_added_imgs += 1
                for cid, *_ in rows2:
                    offline_added_boxes[cid] += 1

    # 4. Write data.yaml & config files
    v1_yaml = yaml.safe_load(CLEAN_V1_YAML.read_text(encoding="utf-8"))
    names_dict = v1_yaml["names"]

    dataset_yaml = {
        "path": OUT_DIR.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": 52,
        "names": names_dict,
    }
    for yaml_path in (OUT_DIR / "data.yaml", CFG_DIR / "data.yaml"):
        yaml_path.write_text(
            yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    train_args = {
        "dataset": "clean_v2_aug",
        "imgsz": 640,
        "epochs": 80,
        "patience": 15,
        "batch": 16,
        "seed": SEED,
        "fliplr": 0.0,
        "flipud": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.4,
        "degrees": 5.0,
        "translate": 0.1,
        "scale": 0.4,
        "mosaic": 0.8,
    }
    (CFG_DIR / "train_args.yaml").write_text(
        yaml.safe_dump(train_args, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    # 5. Export summary CSV + JSON metadata
    summary_rows = []
    for _, row in tiers_df.iterrows():
        cid = int(row["class_id"])
        v1_tr = v1_counts["train"][cid]
        rf_tr = rf_added_boxes[cid]
        off_tr = offline_added_boxes[cid]
        summary_rows.append({
            "class_id": cid,
            "name_vi": row["name_vi"],
            "tier": row["tier"],
            "f1_yolo": row["f1_yolo"],
            "f1_rtdetr": row["f1_rtdetr"],
            "f1_mean": row["f1_mean"],
            "clean_v1_train_boxes": v1_tr,
            "roboflow_added_boxes": rf_tr,
            "offline_aug_boxes": off_tr,
            "clean_v2_aug_train_boxes": v1_tr + rf_tr + off_tr,
            "val_boxes_fixed": v1_counts["val"][cid],
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "clean_v2_aug_summary.csv", index=False, encoding="utf-8-sig")

    meta = {
        "q1_f1_mean": q1,
        "q2_median_f1_mean": q2,
        "clean_v1_train_images": len(list((CLEAN_V1_IMAGES / "train").glob("*.*"))),
        "clean_v1_val_images": len(list((CLEAN_V1_IMAGES / "val").glob("*.*"))),
        "roboflow_added_images": rf_added_imgs,
        "offline_aug_images": offline_added_imgs,
        "clean_v2_aug_train_images": len(list((OUT_DIR / "images" / "train").glob("*.*"))),
        "clean_v2_aug_val_images": len(list((OUT_DIR / "images" / "val").glob("*.*"))),
        "roboflow_filter_stats": dict(rf_stats),
        "uncovered_tier1_tier2_classes": sorted(uncovered_targets),
    }
    (OUT_DIR / "build_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== BUILD COMPLETE ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

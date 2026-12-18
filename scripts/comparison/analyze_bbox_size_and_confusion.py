"""Analyze Recall/Precision/F1 by GT/Pred bbox size (Small/Medium/Large) and Top-10 confusion pairs
on clean_v1 val (355 images, 805 GT boxes), plus plot clean_v1 vs clean_v2_aug gains.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from ultralytics import RTDETR, YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "comparison") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "comparison"))

from compare_all_models import (  # noqa: E402
    CLASS_MAPPING_FILE,
    DATASET_DIR,
    DETECTION_MANIFEST,
    IMAGE_MANIFEST,
    OUT_DIR,
    iou_xyxy,
    read_csv,
)

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

SMALL_MAX_AREA = 32 * 32      # 1024 px^2
MEDIUM_MAX_AREA = 96 * 96     # 9216 px^2


def size_bucket(box: tuple[float, float, float, float]) -> str:
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if area < SMALL_MAX_AREA:
        return "Small (<32x32)"
    if area < MEDIUM_MAX_AREA:
        return "Medium (32-96)"
    return "Large (>=96x96)"


def load_class_names() -> dict[int, str]:
    return {int(r["class_id"]): r["name_vi"] for r in read_csv(CLASS_MAPPING_FILE)}


def evaluate_model_details(
    model_name: str,
    detector_cls: type[YOLO] | type[RTDETR],
    weights_path: Path,
    val_images: list[dict[str, str]],
    gt_by_image: dict[str, list[dict[str, Any]]],
    class_names: dict[int, str],
    *,
    conf_thres: float = 0.25,
    iou_nms: float = 0.45,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    detector = detector_cls(str(weights_path))
    buckets = ["Small (<32x32)", "Medium (32-96)", "Large (>=96x96)"]
    gt_cnt = Counter()
    tp_cnt = Counter()
    fp_cnt = Counter()
    confusion_cnt: Counter[tuple[int, int]] = Counter()

    for img_row in val_images:
        img_path = DATASET_DIR / img_row["image_path"]
        gt_boxes = gt_by_image[img_row["filename"]]
        for g in gt_boxes:
            gt_cnt[size_bucket(g["box"])] += 1

        frame = cv2.imread(str(img_path))
        results = detector.predict(frame, imgsz=640, conf=conf_thres, iou=iou_nms, verbose=False, device="cpu")
        boxes = results[0].boxes
        preds: list[dict[str, Any]] = []
        if boxes is not None and len(boxes):
            for box, cid, sc in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int), boxes.conf.cpu().numpy()):
                preds.append({
                    "box": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    "class_id": int(cid),
                    "score": float(sc),
                })

        used_gt: set[int] = set()
        ordered = sorted(range(len(preds)), key=lambda i: (preds[i]["score"], -i), reverse=True)
        for p_idx in ordered:
            p = preds[p_idx]
            best_same_iou = 0.0
            best_same_gt = -1
            best_any_iou = 0.0
            best_any_gt = -1

            for gt_idx, gt in enumerate(gt_boxes):
                ov = iou_xyxy(p["box"], gt["box"])
                if ov > best_any_iou:
                    best_any_iou = ov
                    best_any_gt = gt_idx
                if gt_idx not in used_gt and gt["class_id"] == p["class_id"] and ov > best_same_iou:
                    best_same_iou = ov
                    best_same_gt = gt_idx

            if best_same_gt >= 0 and best_same_iou >= 0.5:
                used_gt.add(best_same_gt)
                tp_cnt[size_bucket(gt_boxes[best_same_gt]["box"])] += 1
            else:
                fp_cnt[size_bucket(p["box"])] += 1
                if best_any_gt >= 0 and best_any_iou >= 0.5 and gt_boxes[best_any_gt]["class_id"] != p["class_id"]:
                    confusion_cnt[(gt_boxes[best_any_gt]["class_id"], p["class_id"])] += 1

    size_rows: list[dict[str, Any]] = []
    for b in buckets:
        gt_n = gt_cnt[b]
        tp_n = tp_cnt[b]
        fp_n = fp_cnt[b]
        fn_n = gt_n - tp_n
        prec = tp_n / (tp_n + fp_n) if (tp_n + fp_n) else 0.0
        rec = tp_n / gt_n if gt_n else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        size_rows.append({
            "model": model_name,
            "size_tier": b,
            "gt_count": gt_n,
            "tp": tp_n,
            "fp": fp_n,
            "fn": fn_n,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    conf_rows: list[dict[str, Any]] = []
    for (gt_cid, pred_cid), cnt in confusion_cnt.most_common(10):
        conf_rows.append({
            "model": model_name,
            "gt_class_id": gt_cid,
            "gt_name_vi": class_names.get(gt_cid, str(gt_cid)),
            "pred_class_id": pred_cid,
            "pred_name_vi": class_names.get(pred_cid, str(pred_cid)),
            "count": cnt,
        })
    return size_rows, conf_rows


def plot_size_and_tier_gains(size_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=160)

    # Panel 1: Recall by bbox size
    tiers = ["Small (<32x32)", "Medium (32-96)", "Large (>=96x96)"]
    tier_labels = ["Nhỏ (<32×32 px)\nn = 272", "Vừa (32–96 px)\nn = 443", "Lớn (≥96×96 px)\nn = 90"]
    models = ["YOLO11n (clean_v1)", "YOLO11n (clean_v2_aug)", "RT-DETR-L (clean_v1)", "RT-DETR-L (clean_v2_aug)"]
    colors = ["#93C5FD", "#2563EB", "#F9A8D4", "#DB2777"]
    x = np.arange(len(tiers))
    width = 0.20

    for idx, m in enumerate(models):
        sub = size_df[size_df["model"] == m].set_index("size_tier")
        vals = [float(sub.loc[t, "recall"]) * 100.0 for t in tiers]
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=m, color=colors[idx])
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Recall (%)", fontsize=10.5)
    ax1.set_ylim(0, 108)
    ax1.set_title("Recall theo 3 nhóm kích thước Bbox (clean_v1 val)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Top weak-class F1 gains for YOLO11n (clean_v1 vs clean_v2_aug)
    y_v1 = pd.read_csv(OUT_DIR / "yolo_clean_val_per_class.csv")
    y_v2 = pd.read_csv(OUT_DIR / "yolo_clean_v2_aug_val_per_class.csv")
    merged = y_v1.merge(y_v2, on=["class_id", "name_vi"], suffixes=("_v1", "_v2"))
    merged = merged[merged["gt_count_v1"] > 0].copy()
    merged["f1_v1"] = merged["f1_v1"].astype(float)
    merged["f1_v2"] = merged["f1_v2"].astype(float)
    merged["gain"] = merged["f1_v2"] - merged["f1_v1"]
    top_gain = merged.sort_values("gain", ascending=False).head(10).iloc[::-1]

    y_pos = np.arange(len(top_gain))
    h_bar = 0.36
    ax2.barh(y_pos - h_bar / 2, top_gain["f1_v1"] * 100.0, h_bar, label="YOLO11n (clean_v1)", color="#93C5FD")
    ax2.barh(y_pos + h_bar / 2, top_gain["f1_v2"] * 100.0, h_bar, label="YOLO11n (clean_v2_aug)", color="#2563EB")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"#{int(r['class_id'])} {r['name_vi'][:28]}" for _, r in top_gain.iterrows()], fontsize=8.5)
    ax2.set_xlabel("F1-score (%)", fontsize=10.5)
    ax2.set_xlim(0, 108)
    ax2.set_title("Top 10 lớp cải thiện F1 mạnh nhất sau tăng cường dữ liệu (YOLO11n)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    for idx, (_, r) in enumerate(top_gain.iterrows()):
        ax2.text(r["f1_v2"] * 100.0 + 1.0, idx + h_bar / 2, f"+{r['gain']*100:.1f}%", va="center", fontsize=8, color="#1D4ED8", fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "06_bbox_size_and_tier_gain.png")
    plt.close(fig)


def main() -> None:
    class_names = load_class_names()
    val_images = [row for row in read_csv(IMAGE_MANIFEST) if row["split"] == "val"]
    gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(DETECTION_MANIFEST):
        if row["split"] == "val":
            gt_by_image[row["filename"]].append({
                "class_id": int(row["class_id"]),
                "box": (float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"])),
            })

    specs = [
        ("YOLO11n (clean_v1)", YOLO, ROOT / "models" / "yolo" / "clean_v1" / "yolo11n" / "weights" / "best.pt"),
        ("YOLO11n (clean_v2_aug)", YOLO, ROOT / "models" / "yolo" / "clean_v2_aug" / "yolo11n" / "weights" / "best.pt"),
        ("RT-DETR-L (clean_v1)", RTDETR, ROOT / "models" / "rtdetr" / "clean_v1" / "rtdetr_l" / "weights" / "best.pt"),
        ("RT-DETR-L (clean_v2_aug)", RTDETR, ROOT / "models" / "rtdetr" / "clean_v2_aug" / "rtdetr_l" / "weights" / "best.pt"),
    ]

    all_size_rows: list[dict[str, Any]] = []
    all_conf_rows: list[dict[str, Any]] = []
    for name, cls, wpath in specs:
        print(f"Analyzing {name}...")
        s_rows, c_rows = evaluate_model_details(name, cls, wpath, val_images, gt_by_image, class_names)
        all_size_rows.extend(s_rows)
        all_conf_rows.extend(c_rows)

    size_df = pd.DataFrame(all_size_rows)
    conf_df = pd.DataFrame(all_conf_rows)
    size_df.to_csv(OUT_DIR / "bbox_size_metrics.csv", index=False, encoding="utf-8-sig")
    conf_df.to_csv(OUT_DIR / "top10_confusion_pairs.csv", index=False, encoding="utf-8-sig")
    plot_size_and_tier_gains(size_df)

    print("\n=== BBOX SIZE METRICS ===")
    print(size_df.to_string(index=False))
    print("\n=== TOP CONFUSION PAIRS ===")
    print(conf_df.to_string(index=False))


if __name__ == "__main__":
    main()

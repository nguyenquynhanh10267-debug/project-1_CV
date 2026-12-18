"""Compare SVM, Custom CNN, ResNet18, YOLO11n, and (when available) RT-DETR-L on clean_v1."""

from __future__ import annotations

import csv
import json
import sys
import time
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

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

DATASET_DIR = ROOT / "data" / "processed" / "clean_v1"
METADATA_DIR = DATASET_DIR / "metadata"
IMAGE_MANIFEST = METADATA_DIR / "image_manifest.csv"
DETECTION_MANIFEST = METADATA_DIR / "detection_manifest.csv"
CLASS_MAPPING_FILE = METADATA_DIR / "class_mapping.csv"

SVM_CLASSIFY_CSV = ROOT / "reports" / "stage6c1" / "metrics_comparison.csv"
SVM_FEWSHOT_CSV = ROOT / "reports" / "stage6c1" / "few_shot_group_metrics.csv"
SVM_E2E_CSV = ROOT / "reports" / "stage6e" / "full_validation" / "metrics_comparison.csv"
SVM_E2E_PER_CLASS_CSV = ROOT / "reports" / "stage6e" / "full_validation" / "per_class_metrics.csv"
SVM_BALANCED_FILE = ROOT / "models" / "svm" / "clean_v1" / "classifier_balanced" / "svm_model.joblib"
GATE_FILE = ROOT / "models" / "svm" / "clean_v1" / "background_gate" / "background_gate.joblib"

CNN_META_FILE = ROOT / "models" / "cnn" / "clean_v1" / "metadata.json"
CNN_FEWSHOT_CSV = ROOT / "reports" / "stage8_cnn" / "few_shot_group_metrics.csv"
CNN_E2E_PER_CLASS_CSV = ROOT / "reports" / "stage8_cnn" / "e2e_detection_per_class.csv"

RESNET_META_FILE = ROOT / "models" / "resnet18" / "clean_v1" / "metadata.json"
RESNET_FEWSHOT_CSV = ROOT / "reports" / "stage9_resnet18" / "few_shot_group_metrics.csv"
RESNET_E2E_PER_CLASS_CSV = ROOT / "reports" / "stage9_resnet18" / "e2e_detection_per_class.csv"

YOLO_DIR = ROOT / "models" / "yolo" / "clean_v1" / "yolo11n"
YOLO_WEIGHTS = YOLO_DIR / "weights" / "best.pt"
YOLO_RESULTS_CSV = YOLO_DIR / "results.csv"

RTDETR_DIR = ROOT / "models" / "rtdetr" / "clean_v1" / "rtdetr_l"
RTDETR_WEIGHTS = RTDETR_DIR / "weights" / "best.pt"
RTDETR_RESULTS_CSV = RTDETR_DIR / "results.csv"

OUT_DIR = ROOT / "reports" / "comparison"

CLASS_IDS = list(range(52))
EXPECTED_VAL_IMAGES = 355
EXPECTED_VAL_GT = 805
IOU_THRESHOLD = 0.5


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def iou_xyxy(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_ultralytics_detector_on_clean_val(
    detector_cls: type[YOLO] | type[RTDETR],
    weights_path: Path,
    results_csv_path: Path,
    class_mapping: dict[int, dict[str, Any]],
    *,
    conf_thres: float = 0.25,
    iou_nms: float = 0.45,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run an Ultralytics detector (YOLO or RTDETR) on 355 clean_v1 val images with Stage 6E greedy IoU >= 0.5 matching."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing detector weights: {weights_path}")

    val_images = [row for row in read_csv(IMAGE_MANIFEST) if row["split"] == "val"]
    if len(val_images) != EXPECTED_VAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_VAL_IMAGES} val images, found {len(val_images)}.")

    gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(DETECTION_MANIFEST):
        if row["split"] == "val":
            gt_by_image[row["filename"]].append({
                "class_id": int(row["class_id"]),
                "box": (float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"])),
            })

    total_gt = sum(len(v) for v in gt_by_image.values())
    if total_gt != EXPECTED_VAL_GT:
        raise ValueError(f"Expected {EXPECTED_VAL_GT} val GT boxes, found {total_gt}.")

    detector = detector_cls(str(weights_path))
    param_count = sum(p.numel() for p in detector.model.parameters())

    first_img = cv2.imread(str(DATASET_DIR / val_images[0]["image_path"]))
    _ = detector.predict(first_img, imgsz=640, conf=conf_thres, iou=iou_nms, verbose=False, device="cpu")

    total_tp = 0
    total_preds = 0
    per_class_tp: Counter[int] = Counter()
    per_class_pred: Counter[int] = Counter()
    per_class_gt: Counter[int] = Counter()
    total_infer_seconds = 0.0

    for img_row in val_images:
        img_path = DATASET_DIR / img_row["image_path"]
        gt_boxes = gt_by_image[img_row["filename"]]
        for g in gt_boxes:
            per_class_gt[g["class_id"]] += 1

        t0 = time.perf_counter()
        frame = cv2.imread(str(img_path))
        results = detector.predict(frame, imgsz=640, conf=conf_thres, iou=iou_nms, verbose=False, device="cpu")
        total_infer_seconds += time.perf_counter() - t0

        boxes = results[0].boxes
        preds: list[dict[str, Any]] = []
        if boxes is not None and len(boxes):
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            for box, cid, sc in zip(xyxy_arr, cls_arr, conf_arr):
                preds.append({
                    "box": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    "class_id": int(cid),
                    "score": float(sc),
                })

        total_preds += len(preds)
        for p in preds:
            per_class_pred[p["class_id"]] += 1

        used_gt: set[int] = set()
        ordered = sorted(range(len(preds)), key=lambda i: (preds[i]["score"], -i), reverse=True)
        for p_idx in ordered:
            p = preds[p_idx]
            best_iou = 0.0
            best_gt = -1
            for gt_idx, gt in enumerate(gt_boxes):
                if gt_idx in used_gt or gt["class_id"] != p["class_id"]:
                    continue
                ov = iou_xyxy(p["box"], gt["box"])
                if ov > best_iou:
                    best_iou = ov
                    best_gt = gt_idx
            if best_gt >= 0 and best_iou >= IOU_THRESHOLD:
                used_gt.add(best_gt)
                total_tp += 1
                per_class_tp[p["class_id"]] += 1

    micro_p = total_tp / total_preds if total_preds else 0.0
    micro_r = total_tp / total_gt if total_gt else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    per_class_rows: list[dict[str, Any]] = []
    macro_ps, macro_rs, macro_f1s = [], [], []
    for cid in CLASS_IDS:
        gt_c = per_class_gt[cid]
        pred_c = per_class_pred[cid]
        tp_c = per_class_tp[cid]
        if gt_c == 0:
            per_class_rows.append({
                "class_id": cid,
                "name_vi": class_mapping[cid]["name_vi"],
                "gt_count": 0,
                "pred_count": pred_c,
                "tp": 0,
                "precision": "N/A",
                "recall": "N/A",
                "f1": "N/A",
            })
            continue
        p_c = tp_c / pred_c if pred_c else 0.0
        r_c = tp_c / gt_c
        f1_c = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) else 0.0
        macro_ps.append(p_c)
        macro_rs.append(r_c)
        macro_f1s.append(f1_c)
        per_class_rows.append({
            "class_id": cid,
            "name_vi": class_mapping[cid]["name_vi"],
            "gt_count": gt_c,
            "pred_count": pred_c,
            "tp": tp_c,
            "precision": p_c,
            "recall": r_c,
            "f1": f1_c,
        })

    train_seconds_t4 = 0.0
    completed_epochs = 0
    best_epoch = 0
    best_map50 = 0.0
    best_map50_95 = 0.0
    best_prec = 0.0
    best_rec = 0.0
    if results_csv_path.is_file():
        res_df = pd.read_csv(results_csv_path)
        res_df.columns = [c.strip() for c in res_df.columns]
        best_row = res_df.loc[res_df["metrics/mAP50(B)"].idxmax()]
        final_row = res_df.iloc[-1]
        train_seconds_t4 = float(final_row["time"])
        completed_epochs = len(res_df)
        best_epoch = int(best_row["epoch"])
        best_map50 = float(best_row["metrics/mAP50(B)"])
        best_map50_95 = float(best_row["metrics/mAP50-95(B)"])
        best_prec = float(best_row["metrics/precision(B)"])
        best_rec = float(best_row["metrics/recall(B)"])

    summary = {
        "images": len(val_images),
        "gt_boxes": total_gt,
        "predictions": total_preds,
        "tp": total_tp,
        "fp": total_preds - total_tp,
        "fn": total_gt - total_tp,
        "precision_micro": micro_p,
        "recall_micro": micro_r,
        "f1_micro": micro_f1,
        "precision_macro": float(np.mean(macro_ps)),
        "recall_macro": float(np.mean(macro_rs)),
        "f1_macro": float(np.mean(macro_f1s)),
        "mean_seconds_per_image_cpu": total_infer_seconds / len(val_images),
        "fps_cpu": len(val_images) / total_infer_seconds,
        "param_count": param_count,
        "weights_size_bytes": weights_path.stat().st_size,
        "train_seconds_t4": train_seconds_t4,
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "ultralytics_best_map50": best_map50,
        "ultralytics_best_map50_95": best_map50_95,
        "ultralytics_best_precision": best_prec,
        "ultralytics_best_recall": best_rec,
    }
    return summary, per_class_rows


def plot_crop_classification(
    svm_rows: dict[str, Any],
    cnn_meta: dict[str, Any],
    resnet_meta: dict[str, Any],
    out_path: Path,
) -> None:
    svm_few = {r["train_frequency_group"]: r for r in read_csv(SVM_FEWSHOT_CSV)}
    cnn_few = {r["group"]: r for r in read_csv(CNN_FEWSHOT_CSV)}
    res_few = {r["group"]: r for r in read_csv(RESNET_FEWSHOT_CSV)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8), dpi=160)
    keys = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro P"),
        ("macro_recall", "Macro R"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
    ]
    x = np.arange(len(keys))
    w = 0.20
    cnn_m = cnn_meta["classification_metrics"]
    res_m = resnet_meta["classification_metrics"]

    series = [
        ("SVM Baseline", [float(svm_rows["baseline"][k]) * 100 for k, _ in keys], "#94A3B8"),
        ("SVM Balanced", [float(svm_rows["balanced"][k]) * 100 for k, _ in keys], "#3B82F6"),
        ("TrafficSignCNN", [float(cnn_m[k]) * 100 for k, _ in keys], "#10B981"),
        ("ResNet18 (Pretrained)", [float(res_m[k]) * 100 for k, _ in keys], "#8B5CF6"),
    ]
    for idx, (label, vals, color) in enumerate(series):
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, vals, w, label=label, color=color)
        for b in bars:
            h = b.get_height()
            ax1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in keys], fontsize=9)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Phần trăm (%)")
    ax1.set_title("So sánh phân loại ảnh crop (802 mẫu Validation clean_v1)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

    groups = ["Very few (<=10 train)", "Few (11-30 train)", "More (>30 train)"]
    gx = np.arange(len(groups))
    g_series = [
        ("SVM Baseline", [float(svm_few[g]["mean_f1_baseline"]) * 100 for g in groups], "#94A3B8"),
        ("SVM Balanced", [float(svm_few[g]["mean_f1_balanced"]) * 100 for g in groups], "#3B82F6"),
        ("TrafficSignCNN", [float(cnn_few[g]["cnn_macro_f1"]) * 100 for g in groups], "#10B981"),
        ("ResNet18 (Pretrained)", [float(res_few[g]["resnet18_macro_f1"]) * 100 for g in groups], "#8B5CF6"),
    ]
    for idx, (label, vals, color) in enumerate(g_series):
        offset = (idx - 1.5) * w
        bars = ax2.bar(gx + offset, vals, w, label=label, color=color)
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    ax2.set_xticks(gx)
    ax2.set_xticklabels(["Ít mẫu (<=10)", "Trung bình (11-30)", "Nhiều (>30)"])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("Độ ổn định trên các lớp ít dữ liệu (Few-shot groups)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_e2e_detection_models(
    model_entries: list[tuple[str, str, dict[str, Any], str]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0), dpi=160)

    metrics = [
        ("precision_micro", "Micro Precision"),
        ("recall_micro", "Micro Recall"),
        ("f1_micro", "Micro F1"),
        ("f1_macro", "Macro F1 (43 lớp)"),
    ]
    x = np.arange(len(metrics))
    n = len(model_entries)
    w = min(0.20, 0.78 / n)

    for idx, (full_lbl, _, data, color) in enumerate(model_entries):
        offset = (idx - (n - 1) / 2.0) * w
        vals = [float(data[k]) * 100 for k, _ in metrics]
        bars = ax1.bar(x + offset, vals, w, label=full_lbl, color=color)
        for b in bars:
            h = b.get_height()
            ax1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics])
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Phần trăm (%)")
    ax1.set_title("Detection End-to-End trên 355 ảnh Validation (IoU >= 0.5)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5)

    short_labels = [short_lbl for _, short_lbl, _, _ in model_entries]
    tps = [int(d["tp"]) for _, _, d, _ in model_entries]
    fps = [int(d["fp"]) for _, _, d, _ in model_entries]
    fns = [int(d["fn"]) for _, _, d, _ in model_entries]

    cx = np.arange(len(short_labels))
    w2 = 0.25
    b_tp = ax2.bar(cx - w2, tps, w2, label="True Positives (Đúng)", color="#10B981")
    b_fp = ax2.bar(cx, fps, w2, label="False Positives (Báo nhầm)", color="#EF4444")
    b_fn = ax2.bar(cx + w2, fns, w2, label="False Negatives (Bỏ sót)", color="#64748B")
    for bars in (b_tp, b_fp, b_fn):
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{int(h)}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    ax2.set_xticks(cx)
    ax2.set_xticklabels(short_labels, fontsize=8.5)
    ax2.set_ylim(0, max(fps) * 1.15)
    ax2.set_ylabel("Số lượng Bounding Box (Tổng GT = 805)")
    ax2.set_title("Phân tích TP / FP / FN trên 355 ảnh (805 biển báo GT)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_tradeoff(records: list[dict[str, Any]], colors: list[str], out_path: Path) -> None:
    fig, axes_grid = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=160)
    ax_fps, ax_train, ax_size, ax_scatter = axes_grid.ravel()

    names = [r["short_name"] for r in records]
    x = np.arange(len(names))

    # 1. Inference FPS on CPU
    fps_vals = [float(r["fps_cpu"]) for r in records]
    ms_vals = [float(r["ms_per_image_cpu"]) for r in records]
    bars1 = ax_fps.bar(x, fps_vals, 0.55, color=colors)
    for b, ms in zip(bars1, ms_vals):
        h = b.get_height()
        ax_fps.annotate(f"{h:.1f} FPS\n({ms:.1f} ms)", (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax_fps.set_xticks(x)
    ax_fps.set_xticklabels(names, fontsize=8.5)
    ax_fps.set_ylim(0, max(fps_vals) * 1.28)
    ax_fps.set_ylabel("Tốc độ xử lý trên CPU (FPS)")
    ax_fps.set_title("1. Tốc độ suy luận End-to-End trên CPU")
    ax_fps.grid(axis="y", linestyle="--", alpha=0.4)

    # 2. Total wall-clock training + HPO time (minutes)
    train_mins = [float(r["total_wallclock_train_minutes"]) for r in records]
    hw_notes = [str(r["train_time_label"]) for r in records]
    bars_t = ax_train.bar(x, train_mins, 0.55, color=colors)
    for b, note in zip(bars_t, hw_notes):
        h = b.get_height()
        ax_train.annotate(note, (b.get_x() + b.get_width() / 2, h),
                          ha="center", va="bottom", fontsize=7.8, xytext=(0, 2), textcoords="offset points")
    ax_train.set_xticks(x)
    ax_train.set_xticklabels(names, fontsize=8.5)
    ax_train.set_ylim(0, max(train_mins) * 1.28)
    ax_train.set_ylabel("Thời gian thực tế (Phút)")
    ax_train.set_title("2. Tổng thời gian Huấn luyện & Tinh chỉnh thực tế (Wall-clock)")
    ax_train.grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Model storage footprint (MB)
    size_vals = [float(r["size_mb"]) for r in records]
    bars2 = ax_size.bar(x, size_vals, 0.55, color=colors)
    for b in bars2:
        h = b.get_height()
        ax_size.annotate(f"{h:.2f} MB", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=8.5, xytext=(0, 2), textcoords="offset points")
    ax_size.set_xticks(x)
    ax_size.set_xticklabels(names, fontsize=8.5)
    ax_size.set_ylim(0, max(size_vals) * 1.22)
    ax_size.set_ylabel("Dung lượng trọng số (MB)")
    ax_size.set_title("3. Kích thước lưu trữ Model")
    ax_size.grid(axis="y", linestyle="--", alpha=0.4)

    # 4. Accuracy vs Speed tradeoff
    f1_vals = [float(r["e2e_f1_micro"]) * 100 for r in records]
    for r, fps, f1, sz, col in zip(records, fps_vals, f1_vals, size_vals, colors):
        if r["short_name"] == "RT-DETR-L":
            off = (45, 16)
        elif r["short_name"] == "ResNet18":
            off = (0, 22)
        else:
            off = (0, 14)
        ax_scatter.scatter(fps, f1, s=max(110, sz * 10), color=col, alpha=0.85, edgecolors="black", linewidth=1.2)
        ax_scatter.annotate(
            f"{r['short_name']}\n({fps:.1f} FPS, F1={f1:.1f}%)",
            (fps, f1),
            textcoords="offset points",
            xytext=off,
            ha="center",
            fontsize=8,
        )
    ax_scatter.set_xlabel("Tốc độ trên CPU (FPS — cao hơn là nhanh hơn)")
    ax_scatter.set_ylabel("End-to-End Micro F1 (%)")
    ax_scatter.set_xlim(0, max(fps_vals) * 1.28)
    ax_scatter.set_ylim(0, 105)
    ax_scatter.set_title("4. Đánh đổi Hiệu năng vs Tốc độ (cỡ bóng ~ MB)")
    ax_scatter.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1_models(
    per_class_series: list[tuple[str, dict[int, dict[str, Any]], str]],
    class_mapping: dict[int, dict[str, Any]],
    out_path: Path,
) -> None:
    ref_pc = per_class_series[-1][1]
    valid_cids = [
        cid for cid in CLASS_IDS
        if int(ref_pc[cid]["gt_count"]) > 0 and per_class_series[0][1][cid]["f1"] != "N/A"
    ]
    top_cids = sorted(valid_cids, key=lambda c: int(ref_pc[c]["gt_count"]), reverse=True)[:18]

    labels = [f"{c}: {class_mapping[c]['name_en'][:20]} (n={ref_pc[c]['gt_count']})" for c in top_cids]
    y = np.arange(len(top_cids))
    n = len(per_class_series)
    h = min(0.20, 0.80 / n)

    fig, ax = plt.subplots(figsize=(14, 11), dpi=160)
    for idx, (label, pc_map, color) in enumerate(per_class_series):
        offset = ((n - 1) / 2.0 - idx) * h
        vals = [float(pc_map[c]["f1"]) * 100 for c in top_cids]
        ax.barh(y + offset, vals, h, label=label, color=color)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Detection F1-score (%) trên Clean Validation")
    ax.set_title(f"So sánh Detection F1 theo lớp — {n} Mô hình (Top 18 lớp nhiều mẫu nhất)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    class_mapping = {
        int(r["class_id"]): {
            "class_id": int(r["class_id"]),
            "name_vi": r["name_vi"],
            "name_en": r["name_en"],
        }
        for r in read_csv(CLASS_MAPPING_FILE)
    }

    svm_cls_rows = {r["model"]: r for r in read_csv(SVM_CLASSIFY_CSV)}
    svm_e2e_rows = {r["configuration"]: r for r in read_csv(SVM_E2E_CSV)}
    svm_c = svm_e2e_rows["C"]
    svm_e2e = {
        "predictions": int(svm_c["proposals_or_predictions"]),
        "tp": int(svm_c["matched_true_positives"]),
        "fp": int(svm_c["proposals_or_predictions"]) - int(svm_c["matched_true_positives"]),
        "fn": EXPECTED_VAL_GT - int(svm_c["matched_true_positives"]),
        "precision_micro": float(svm_c["precision_micro"]),
        "recall_micro": float(svm_c["recall_micro"]),
        "f1_micro": float(svm_c["f1_micro"]),
        "precision_macro": float(svm_c["precision_macro"]),
        "recall_macro": float(svm_c["recall_macro"]),
        "f1_macro": float(svm_c["f1_macro"]),
        "mean_seconds_per_image": float(svm_c["mean_pipeline_runtime_seconds_per_image"]),
        "fps": 1.0 / float(svm_c["mean_pipeline_runtime_seconds_per_image"]),
    }

    cnn_meta = json.loads(CNN_META_FILE.read_text(encoding="utf-8"))
    cnn_e2e = cnn_meta["e2e_detection_metrics"]

    resnet_meta = json.loads(RESNET_META_FILE.read_text(encoding="utf-8"))
    resnet_e2e = resnet_meta["e2e_detection_metrics"]

    print("Evaluating YOLO11n (best.pt) on 355 clean validation images (CPU)...")
    yolo_e2e, yolo_per_class = evaluate_ultralytics_detector_on_clean_val(
        YOLO, YOLO_WEIGHTS, YOLO_RESULTS_CSV, class_mapping
    )
    write_csv(
        OUT_DIR / "yolo_clean_val_per_class.csv",
        yolo_per_class,
        ["class_id", "name_vi", "gt_count", "pred_count", "tp", "precision", "recall", "f1"],
    )

    has_rtdetr = RTDETR_WEIGHTS.is_file()
    rtdetr_e2e: dict[str, Any] | None = None
    rtdetr_per_class: list[dict[str, Any]] = []
    if has_rtdetr:
        print("Evaluating RT-DETR-L (best.pt) on 355 clean validation images (CPU)...")
        rtdetr_e2e, rtdetr_per_class = evaluate_ultralytics_detector_on_clean_val(
            RTDETR, RTDETR_WEIGHTS, RTDETR_RESULTS_CSV, class_mapping
        )
        write_csv(
            OUT_DIR / "rtdetr_clean_val_per_class.csv",
            rtdetr_per_class,
            ["class_id", "name_vi", "gt_count", "pred_count", "tp", "precision", "recall", "f1"],
        )
    else:
        print(f"ℹ️ Chưa có trọng số RT-DETR tại {RTDETR_WEIGHTS} — tạm so sánh 4 model hiện có.")

    svm_size_mb = (SVM_BALANCED_FILE.stat().st_size + GATE_FILE.stat().st_size) / (1024 ** 2)
    cnn_size_mb = cnn_meta["weights_size_bytes"] / (1024 ** 2)
    resnet_size_mb = resnet_meta["weights_size_bytes"] / (1024 ** 2)
    yolo_size_mb = yolo_e2e["weights_size_bytes"] / (1024 ** 2)

    svm_bal_cls = svm_cls_rows["balanced"]
    cnn_cls = cnn_meta["classification_metrics"]
    res_cls = resnet_meta["classification_metrics"]

    records = [
        {
            "model": "Traditional ML (Balanced SVM + Gate)",
            "short_name": "Balanced SVM",
            "task_scope": "Crop Classification + CandGen/Gate E2E",
            "crop_accuracy": float(svm_bal_cls["accuracy"]),
            "crop_macro_f1": float(svm_bal_cls["macro_f1"]),
            "crop_infer_ms": float(svm_bal_cls["inference_seconds_per_crop"]) * 1000,
            "e2e_tp": svm_e2e["tp"],
            "e2e_fp": svm_e2e["fp"],
            "e2e_fn": svm_e2e["fn"],
            "e2e_precision_micro": svm_e2e["precision_micro"],
            "e2e_recall_micro": svm_e2e["recall_micro"],
            "e2e_f1_micro": svm_e2e["f1_micro"],
            "e2e_f1_macro": svm_e2e["f1_macro"],
            "ultralytics_map50": "N/A",
            "ultralytics_map50_95": "N/A",
            "ms_per_image_cpu": svm_e2e["mean_seconds_per_image"] * 1000,
            "fps_cpu": svm_e2e["fps"],
            "size_mb": svm_size_mb,
            "train_loop_seconds": float(svm_bal_cls["training_seconds"]),
            "total_wallclock_train_minutes": round((float(svm_bal_cls["training_seconds"]) + 1.28) / 60.0, 2),
            "train_time_label": "0.3 phút\n(CPU)",
            "train_hardware": "Local CPU",
            "estimated_cost": "0 USD (CPU máy cá nhân)",
        },
        {
            "model": "Deep Learning (TrafficSignCNN + Gate)",
            "short_name": "TrafficSignCNN",
            "task_scope": "Crop Classification + CandGen/Gate E2E",
            "crop_accuracy": float(cnn_cls["accuracy"]),
            "crop_macro_f1": float(cnn_cls["macro_f1"]),
            "crop_infer_ms": (cnn_meta["inference_val_crops_seconds"] / 802.0) * 1000,
            "e2e_tp": cnn_e2e["tp"],
            "e2e_fp": cnn_e2e["fp"],
            "e2e_fn": cnn_e2e["fn"],
            "e2e_precision_micro": cnn_e2e["precision_micro"],
            "e2e_recall_micro": cnn_e2e["recall_micro"],
            "e2e_f1_micro": cnn_e2e["f1_micro"],
            "e2e_f1_macro": cnn_e2e["f1_macro"],
            "ultralytics_map50": "N/A",
            "ultralytics_map50_95": "N/A",
            "ms_per_image_cpu": cnn_e2e["mean_seconds_per_image"] * 1000,
            "fps_cpu": cnn_e2e["fps"],
            "size_mb": cnn_size_mb,
            "train_loop_seconds": cnn_meta["training_seconds"],
            "total_wallclock_train_minutes": round(cnn_meta["training_seconds"] / 60.0, 1),
            "train_time_label": f"{cnn_meta['training_seconds']/60:.1f} phút\n(CPU)",
            "train_hardware": f"Local {cnn_meta['device_trained'].upper()}",
            "estimated_cost": "0 USD (CPU máy cá nhân)",
        },
        {
            "model": "Transfer Learning (ResNet18 + Gate)",
            "short_name": "ResNet18",
            "task_scope": "Crop Classification + CandGen/Gate E2E",
            "crop_accuracy": float(res_cls["accuracy"]),
            "crop_macro_f1": float(res_cls["macro_f1"]),
            "crop_infer_ms": (resnet_meta["inference_val_crops_seconds"] / 802.0) * 1000,
            "e2e_tp": resnet_e2e["tp"],
            "e2e_fp": resnet_e2e["fp"],
            "e2e_fn": resnet_e2e["fn"],
            "e2e_precision_micro": resnet_e2e["precision_micro"],
            "e2e_recall_micro": resnet_e2e["recall_micro"],
            "e2e_f1_micro": resnet_e2e["f1_micro"],
            "e2e_f1_macro": resnet_e2e["f1_macro"],
            "ultralytics_map50": "N/A",
            "ultralytics_map50_95": "N/A",
            "ms_per_image_cpu": resnet_e2e["mean_seconds_per_image"] * 1000,
            "fps_cpu": resnet_e2e["fps"],
            "size_mb": resnet_size_mb,
            "train_loop_seconds": resnet_meta["training_seconds"],
            "total_wallclock_train_minutes": round(resnet_meta["training_seconds"] / 60.0, 1),
            "train_time_label": f"{resnet_meta['training_seconds']/60:.1f} phút\n(CPU)",
            "train_hardware": f"Local {resnet_meta['device_trained'].upper()}",
            "estimated_cost": "0 USD (CPU máy cá nhân)",
        },
        {
            "model": "Object Detection (YOLO11n)",
            "short_name": "YOLO11n",
            "task_scope": "End-to-End Scene Detection",
            "crop_accuracy": "N/A",
            "crop_macro_f1": "N/A",
            "crop_infer_ms": "N/A",
            "e2e_tp": yolo_e2e["tp"],
            "e2e_fp": yolo_e2e["fp"],
            "e2e_fn": yolo_e2e["fn"],
            "e2e_precision_micro": yolo_e2e["precision_micro"],
            "e2e_recall_micro": yolo_e2e["recall_micro"],
            "e2e_f1_micro": yolo_e2e["f1_micro"],
            "e2e_f1_macro": yolo_e2e["f1_macro"],
            "ultralytics_map50": yolo_e2e["ultralytics_best_map50"],
            "ultralytics_map50_95": yolo_e2e["ultralytics_best_map50_95"],
            "ms_per_image_cpu": yolo_e2e["mean_seconds_per_image_cpu"] * 1000,
            "fps_cpu": yolo_e2e["fps_cpu"],
            "size_mb": yolo_size_mb,
            "train_loop_seconds": yolo_e2e["train_seconds_t4"],
            "total_wallclock_train_minutes": 40.0,
            "train_time_label": "~40 phút\n(GPU T4)",
            "train_hardware": "Google Colab Tesla T4 GPU",
            "estimated_cost": "0 USD (Colab Free T4; ~$0.25 nếu thuê GPU)",
        },
    ]
    colors = ["#3B82F6", "#10B981", "#8B5CF6", "#F59E0B"]
    e2e_entries = [
        ("SVM Pipeline", "SVM\nPipeline", svm_e2e, "#3B82F6"),
        ("CNN Pipeline", "CNN\nPipeline", cnn_e2e, "#10B981"),
        ("ResNet18 Pipeline", "ResNet18\nPipeline", resnet_e2e, "#8B5CF6"),
        ("YOLO11n (End-to-End)", "YOLO11n", yolo_e2e, "#F59E0B"),
    ]
    svm_pc = {int(r["class_id"]): r for r in read_csv(SVM_E2E_PER_CLASS_CSV)}
    cnn_pc = {int(r["class_id"]): r for r in read_csv(CNN_E2E_PER_CLASS_CSV)}
    resnet_pc = {int(r["class_id"]): r for r in read_csv(RESNET_E2E_PER_CLASS_CSV)}
    yolo_pc = {int(r["class_id"]): r for r in yolo_per_class}
    per_class_series: list[tuple[str, dict[int, dict[str, Any]], str]] = [
        ("SVM Pipeline (E2E)", svm_pc, "#3B82F6"),
        ("CNN Pipeline (E2E)", cnn_pc, "#10B981"),
        ("ResNet18 Pipeline (E2E)", resnet_pc, "#8B5CF6"),
        ("YOLO11n (E2E)", yolo_pc, "#F59E0B"),
    ]

    rtdetr_md_row = ""
    rtdetr_md_note = ""
    if rtdetr_e2e is not None:
        rt_size_mb = rtdetr_e2e["weights_size_bytes"] / (1024 ** 2)
        records.append({
            "model": "Vision Transformer Detector (RT-DETR-L)",
            "short_name": "RT-DETR-L",
            "task_scope": "End-to-End Scene Detection",
            "crop_accuracy": "N/A",
            "crop_macro_f1": "N/A",
            "crop_infer_ms": "N/A",
            "e2e_tp": rtdetr_e2e["tp"],
            "e2e_fp": rtdetr_e2e["fp"],
            "e2e_fn": rtdetr_e2e["fn"],
            "e2e_precision_micro": rtdetr_e2e["precision_micro"],
            "e2e_recall_micro": rtdetr_e2e["recall_micro"],
            "e2e_f1_micro": rtdetr_e2e["f1_micro"],
            "e2e_f1_macro": rtdetr_e2e["f1_macro"],
            "ultralytics_map50": rtdetr_e2e["ultralytics_best_map50"],
            "ultralytics_map50_95": rtdetr_e2e["ultralytics_best_map50_95"],
            "ms_per_image_cpu": rtdetr_e2e["mean_seconds_per_image_cpu"] * 1000,
            "fps_cpu": rtdetr_e2e["fps_cpu"],
            "size_mb": rt_size_mb,
            "train_loop_seconds": rtdetr_e2e["train_seconds_t4"],
            "total_wallclock_train_minutes": 175.0,
            "train_time_label": "175 phút (2h55p)\n(45p HPO + 2h10p GPU)",
            "train_hardware": "Google Colab Tesla T4 GPU",
            "estimated_cost": "0 USD (Colab Free T4 gần chạm trần phiên; ~$1.0-$1.5 nếu thuê GPU)",
        })
        colors.append("#EC4899")
        e2e_entries.append(("RT-DETR-L (End-to-End)", "RT-DETR-L", rtdetr_e2e, "#EC4899"))
        rt_pc = {int(r["class_id"]): r for r in rtdetr_per_class}
        per_class_series.append(("RT-DETR-L (E2E)", rt_pc, "#EC4899"))
        rtdetr_md_row = (
            f"\n| **RT-DETR-L** (End-to-End, `conf=0.25`) | {rtdetr_e2e['tp']} / {rtdetr_e2e['fp']} / {rtdetr_e2e['fn']} "
            f"| {rtdetr_e2e['precision_micro']*100:.2f}% | {rtdetr_e2e['recall_micro']*100:.2f}% "
            f"| {rtdetr_e2e['f1_micro']*100:.2f}% | {rtdetr_e2e['f1_macro']*100:.2f}% "
            f"| ~2h55p (~45p HPO + 2h10p train GPU) | {rtdetr_e2e['mean_seconds_per_image_cpu']*1000:.1f} ms/ảnh ({rtdetr_e2e['fps_cpu']:.2f} FPS) | {rt_size_mb:.2f} MB |"
        )
        rtdetr_md_note = (
            f"\n\n### 5) RT-DETR-L (Vision Transformer Object Detector)\n"
            f"- Phát hiện trực tiếp không cần NMS với Micro-F1 **{rtdetr_e2e['f1_micro']*100:.2f}%**, Recall **{rtdetr_e2e['recall_micro']*100:.2f}%**, "
            f"mAP@0.5 **{rtdetr_e2e['ultralytics_best_map50']*100:.2f}%**, mAP@0.5:0.95 **{rtdetr_e2e['ultralytics_best_map50_95']*100:.2f}%**.\n"
            f"- Chi phí thời gian huấn luyện cao nhất: tổng cộng **~2 giờ 55 phút trên Colab T4 GPU** (~45 phút tinh chỉnh siêu tham số HPO + ~2 giờ 10 phút huấn luyện 50 epochs); dung lượng lớn ({rt_size_mb:.2f} MB) và tốc độ trên CPU chậm ({rtdetr_e2e['fps_cpu']:.2f} FPS)."
        )

    write_csv(OUT_DIR / "model_comparison_summary.csv", records, list(records[0].keys()))

    plot_crop_classification(svm_cls_rows, cnn_meta, resnet_meta, OUT_DIR / "01_crop_classification_comparison.png")
    plot_e2e_detection_models(e2e_entries, OUT_DIR / "02_e2e_detection_comparison.png")
    plot_efficiency_tradeoff(records, colors, OUT_DIR / "03_speed_size_cost_tradeoff.png")
    plot_per_class_f1_models(per_class_series, class_mapping, OUT_DIR / "04_per_class_f1_comparison.png")

    n_models = len(records)
    title_names = "SVM vs Custom CNN vs ResNet18 vs YOLO11n" + (" vs RT-DETR-L" if rtdetr_e2e else "")
    report = f"""# Báo cáo So sánh Toàn diện {n_models} Mô hình: {title_names}

Đánh giá đồng nhất trên bộ dữ liệu sạch `clean_v1` (Validation: **802 ảnh crop** thuộc 43 lớp cho bài toán phân loại; **355 ảnh cảnh giao thông / 805 ground-truth boxes** cho bài toán phát hiện End-to-End với ngưỡng IoU ≥ 0.5). Không truy cập tập test/unknown.

---

## 1. Bảng tổng hợp các chỉ số

### A. Bài toán Phân loại ảnh Crop (802 mẫu Validation)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Thời gian Train | Suy luận (802 crops) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SVM Baseline (RBF)** | 68.58% | 64.71% | 59.53% | 57.31% | 67.05% | 10.72 s (CPU) | 5.48 s (146.2 crops/s) |
| **SVM Balanced (RBF)** | 70.57% | 72.23% | 71.29% | 68.45% | 69.44% | 15.75 s (CPU) | 7.02 s (114.2 crops/s) |
| **TrafficSignCNN (Scratch, 64×64)** | 91.27% | 87.91% | 88.60% | 87.58% | 91.68% | {cnn_meta['training_seconds']:.1f} s ({cnn_meta['training_seconds']/60:.1f} phút, CPU) | **1.10 s (726.8 crops/s)** |
| **ResNet18 (Pretrained, 96×96)** | **{res_cls['accuracy']*100:.2f}%** | **{res_cls['macro_precision']*100:.2f}%** | **{res_cls['macro_recall']*100:.2f}%** | **{res_cls['macro_f1']*100:.2f}%** | **{res_cls['weighted_f1']*100:.2f}%** | {resnet_meta['training_seconds']:.1f} s ({resnet_meta['training_seconds']/60:.1f} phút, CPU) | {resnet_meta['inference_val_crops_seconds']:.2f} s ({resnet_meta['inference_crops_per_second']:.1f} crops/s) |

### B. Bài toán Phát hiện Biển báo End-to-End (355 ảnh Validation, 805 GT boxes, IoU ≥ 0.5)

| Hệ thống / Mô hình | TP / FP / FN | Micro Precision | Micro Recall | Micro F1 | Macro F1 (43 lớp) | Thời gian Train thực tế | Tốc độ CPU | Dung lượng |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **SVM Pipeline** (CandGen + Gate + SVM) | {svm_e2e['tp']} / {svm_e2e['fp']} / {svm_e2e['fn']} | {svm_e2e['precision_micro']*100:.2f}% | {svm_e2e['recall_micro']*100:.2f}% | {svm_e2e['f1_micro']*100:.2f}% | {svm_e2e['f1_macro']*100:.2f}% | ~17s (CPU) | {svm_e2e['mean_seconds_per_image']*1000:.1f} ms/ảnh ({svm_e2e['fps']:.2f} FPS) | {svm_size_mb:.2f} MB |
| **CNN Pipeline** (CandGen + Gate + CNN) | {cnn_e2e['tp']} / {cnn_e2e['fp']} / {cnn_e2e['fn']} | {cnn_e2e['precision_micro']*100:.2f}% | {cnn_e2e['recall_micro']*100:.2f}% | {cnn_e2e['f1_micro']*100:.2f}% | {cnn_e2e['f1_macro']*100:.2f}% | 12.3 phút (CPU) | **{cnn_e2e['mean_seconds_per_image']*1000:.1f} ms/ảnh ({cnn_e2e['fps']:.2f} FPS)** | **{cnn_size_mb:.2f} MB** |
| **ResNet18 Pipeline** (CandGen + Gate + ResNet18) | {resnet_e2e['tp']} / {resnet_e2e['fp']} / {resnet_e2e['fn']} | {resnet_e2e['precision_micro']*100:.2f}% | {resnet_e2e['recall_micro']*100:.2f}% | {resnet_e2e['f1_micro']*100:.2f}% | {resnet_e2e['f1_macro']*100:.2f}% | 16.0 phút (CPU) | {resnet_e2e['mean_seconds_per_image']*1000:.1f} ms/ảnh ({resnet_e2e['fps']:.2f} FPS) | {resnet_size_mb:.2f} MB |
| **YOLO11n** (End-to-End, `conf=0.25`) | **{yolo_e2e['tp']} / {yolo_e2e['fp']} / {yolo_e2e['fn']}** | **{yolo_e2e['precision_micro']*100:.2f}%** | **{yolo_e2e['recall_micro']*100:.2f}%** | **{yolo_e2e['f1_micro']*100:.2f}%** | **{yolo_e2e['f1_macro']*100:.2f}%** | ~40 phút (GPU T4; loop 27.4p) | {yolo_e2e['mean_seconds_per_image_cpu']*1000:.1f} ms/ảnh ({yolo_e2e['fps_cpu']:.2f} FPS) | {yolo_size_mb:.2f} MB |{rtdetr_md_row}

> Chỉ số Ultralytics chuẩn của **YOLO11n** tại Best Epoch {yolo_e2e['best_epoch']}/47: **mAP@0.5 = {yolo_e2e['ultralytics_best_map50']*100:.2f}%**, **mAP@0.5:0.95 = {yolo_e2e['ultralytics_best_map50_95']*100:.2f}%**.

---

## 2. Nhận xét chi tiết từng mô hình

### 1) Balanced SVM (Traditional ML)
- Nhanh nhất khi huấn luyện (~17s tổng trên CPU), chi phí 0 USD, nhưng Accuracy crop chỉ đạt 70.57% và suy luận E2E chậm nhất ({svm_e2e['fps']:.2f} FPS) do nhân RBF với 52 lớp; nặng {svm_size_mb:.2f} MB.

### 2) TrafficSignCNN (Custom CNN train from scratch)
- Cân bằng xuất sắc giữa độ gọn nhẹ (**{cnn_size_mb:.2f} MB**), tốc độ CPU nhanh nhất (**{cnn_e2e['fps']:.2f} FPS** E2E, **{cnn_meta['inference_crops_per_second']:.1f} crops/s**) và độ chính xác cao (**{cnn_cls['accuracy']*100:.2f}%**). Phù hợp chạy thiết bị yếu/CPU.

### 3) ResNet18 (Transfer Learning ImageNet)
- Đạt độ chính xác phân loại crop cao nhất ({res_cls['accuracy']*100:.2f}% Accuracy, {res_cls['macro_f1']*100:.2f}% Macro-F1) và cải thiện thêm TP cho pipeline E2E ({resnet_e2e['tp']} TP, Micro-F1 {resnet_e2e['f1_micro']*100:.2f}%), chứng minh lợi thế của kết nối dư (Residual) và pretrained ImageNet. Đổi lại file model lớn ({resnet_size_mb:.2f} MB) và suy luận trên CPU chậm hơn Custom CNN ({resnet_e2e['fps']:.2f} FPS).

### 4) YOLO11n (End-to-End Object Detector)
- Vượt trội về tính thực dụng khi phát hiện trực tiếp trên cảnh đường phố ({yolo_e2e['tp']}/805 TP, Micro-F1 **{yolo_e2e['f1_micro']*100:.2f}%**, mAP@0.5 **{yolo_e2e['ultralytics_best_map50']*100:.2f}%**). Tổng thời gian chạy trên Colab T4 GPU khoảng **~40 phút** (nhanh gấp ~4.4 lần tổng quy trình của RT-DETR-L), suy luận CPU vẫn đạt **{yolo_e2e['fps_cpu']:.2f} FPS** và file chỉ nặng **{yolo_size_mb:.2f} MB**.{rtdetr_md_note}

---

## 3. Biểu đồ đã xuất tại `reports/comparison/`
1. `01_crop_classification_comparison.png`
2. `02_e2e_detection_comparison.png`
3. `03_speed_size_cost_tradeoff.png`
4. `04_per_class_f1_comparison.png`
"""
    (OUT_DIR / "model_comparison_report.md").write_text(report, encoding="utf-8")

    print(f"\n=== DONE {n_models}-Model Comparison ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

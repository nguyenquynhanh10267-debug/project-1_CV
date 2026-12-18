"""Stage 8 — Train and evaluate TrafficSignCNN on clean_v1 (classification + Stage 6E pipeline)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import traditional_ml  # noqa: E402, F401
from cnn.dataset import (  # noqa: E402
    CNN_IMAGE_SIZE,
    TrafficSignCropDataset,
    build_eval_transform,
    build_train_transform,
)
from cnn.model import TrafficSignCNN, load_cnn_model  # noqa: E402
from image_processing import find_candidates  # noqa: E402
from traditional_ml.preprocessing import preprocess_for_svm  # noqa: E402


DATASET_DIR = ROOT / "data" / "processed" / "clean_v1"
METADATA_DIR = DATASET_DIR / "metadata"
CLASSIFICATION_MANIFEST = METADATA_DIR / "classification_manifest.csv"
IMAGE_MANIFEST = METADATA_DIR / "image_manifest.csv"
DETECTION_MANIFEST = METADATA_DIR / "detection_manifest.csv"
CLASS_MAPPING_FILE = METADATA_DIR / "class_mapping.csv"
DATASET_METADATA_FILE = METADATA_DIR / "dataset_metadata.json"

HSV_FILE = ROOT / "reports" / "stage6b" / "clean_v1" / "candidate_generator" / "hsv_thresholds.yaml"
GATE_DIR = ROOT / "models" / "svm" / "clean_v1" / "background_gate"
GATE_FILE = GATE_DIR / "background_gate.joblib"
SVM_COMPARE_FILE = ROOT / "reports" / "stage6c1" / "metrics_comparison.csv"
SVM_FEWSHOT_FILE = ROOT / "reports" / "stage6c1" / "few_shot_group_metrics.csv"

MODEL_OUT_DIR = ROOT / "models" / "cnn" / "clean_v1"
REPORT_OUT_DIR = ROOT / "reports" / "stage8_cnn"

CLASS_IDS = list(range(52))
EXPECTED_COUNTS = {"train": 4755, "val": 802}
EXPECTED_VAL_CLASSES = 43
EXPECTED_VAL_IMAGES = 355
EXPECTED_VAL_GT = 805
IOU_THRESHOLD = 0.5
GATE_THRESHOLD = 0.0
GATE_FEATURE_SIZE = 32
GENERATOR_OPTIONS = {
    "min_side": 12,
    "nms_iou_threshold": 0.45,
    "morphology_mode": "open_close",
    "kernel_size": 3,
    "morphology_iterations": 1,
    "min_contour_area": 18.0,
    "aspect_ratio_min": 0.5,
    "aspect_ratio_max": 2.0,
    "max_side_fraction": None,
}
RARE_GROUPS = (
    ("Very few (<=10 train)", 0, 10),
    ("Few (11-30 train)", 11, 30),
    ("More (>30 train)", 31, 10**9),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate TrafficSignCNN on clean_v1.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing best.pt without retraining.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing model/report outputs.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_and_load_data() -> tuple[
    dict[str, list[Path]],
    dict[str, list[int]],
    dict[int, dict[str, Any]],
    dict[int, int],
]:
    meta = json.loads(DATASET_METADATA_FILE.read_text(encoding="utf-8"))
    if meta.get("dataset_version") != "clean_v1" or meta.get("test_accessed") is not False:
        raise ValueError("Dataset metadata does not confirm clean_v1 with test_accessed=False.")

    class_rows = read_csv(CLASS_MAPPING_FILE)
    class_mapping = {
        int(row["class_id"]): {
            "class_id": int(row["class_id"]),
            "name_vi": row["name_vi"],
            "name_en": row["name_en"],
            "train_crops": int(row["train_crops"]),
            "val_crops": int(row["val_crops"]),
        }
        for row in class_rows
    }
    if sorted(class_mapping) != CLASS_IDS:
        raise ValueError("Official class mapping must contain IDs 0..51.")

    manifest_rows = read_csv(CLASSIFICATION_MANIFEST)
    paths: dict[str, list[Path]] = {"train": [], "val": []}
    labels: dict[str, list[int]] = {"train": [], "val": []}
    for row in manifest_rows:
        split = row["split"]
        if split not in paths:
            raise ValueError(f"Unexpected split in classification manifest: {split}")
        crop_path = DATASET_DIR / row["crop_path"]
        if not crop_path.is_file():
            raise FileNotFoundError(f"Missing crop file: {crop_path}")
        paths[split].append(crop_path)
        labels[split].append(int(row["class_id"]))

    for split, expected in EXPECTED_COUNTS.items():
        if len(paths[split]) != expected:
            raise ValueError(f"Expected {expected} {split} crops, found {len(paths[split])}.")

    train_counts = Counter(labels["train"])
    if set(train_counts) != set(CLASS_IDS):
        raise ValueError("Train crops must cover all 52 classes.")
    if len(set(labels["val"])) != EXPECTED_VAL_CLASSES:
        raise ValueError(f"Validation crops expected {EXPECTED_VAL_CLASSES} classes.")

    return paths, labels, class_mapping, dict(train_counts)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    present_classes: list[int],
) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present_classes, average="macro", zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present_classes, average="weighted", zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
    }


def evaluate_crops(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    present_classes: list[int],
    criterion: nn.Module,
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total_samples += len(yb)
            preds = torch.argmax(logits, dim=1)
            all_true.append(yb.cpu().numpy())
            all_pred.append(preds.cpu().numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    metrics = compute_classification_metrics(y_true, y_pred, present_classes)
    return total_loss / max(1, total_samples), metrics, y_true, y_pred


def plot_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=160)

    ax1.plot(epochs, [r["train_loss"] for r in history], label="Train Loss", color="#2563EB", linewidth=2)
    ax1.plot(epochs, [r["val_loss"] for r in history], label="Validation Loss", color="#DC2626", linewidth=2)
    ax1.set_title("Quá trình giảm Loss qua từng Epoch (CNN)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epochs, [r["val_accuracy"] * 100 for r in history], label="Val Accuracy (%)", color="#059669", linewidth=2)
    ax2.plot(epochs, [r["val_macro_f1"] * 100 for r in history], label="Val Macro-F1 (%)", color="#D97706", linewidth=2)
    best_row = max(history, key=lambda r: (r["val_macro_f1"], r["val_accuracy"]))
    ax2.scatter(
        [best_row["epoch"]],
        [best_row["val_macro_f1"] * 100],
        color="#D97706",
        zorder=5,
        s=70,
        label=f"Best Macro-F1 (Epoch {best_row['epoch']}: {best_row['val_macro_f1']*100:.2f}%)",
    )
    ax2.set_title("Độ chính xác & Macro-F1 trên Validation (CNN)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Phần trăm (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    norm_cm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(13, 11), dpi=160)
    im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỉ lệ dự đoán theo hàng (Recall theo lớp)")
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Lớp dự đoán (Class ID 0..51)")
    ax.set_ylabel("Lớp thực tế (Class ID 0..51)")
    ticks = list(range(0, 52, 2))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cnn_vs_svm_metrics(
    cnn_metrics: dict[str, float],
    cnn_groups: list[dict[str, Any]],
    out_path: Path,
) -> None:
    # Load SVM baseline & balanced numbers if available
    svm_rows = {row["model"]: row for row in read_csv(SVM_COMPARE_FILE)} if SVM_COMPARE_FILE.is_file() else {}
    svm_groups = (
        {row["train_frequency_group"]: row for row in read_csv(SVM_FEWSHOT_FILE)}
        if SVM_FEWSHOT_FILE.is_file()
        else {}
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=160)

    metric_keys = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro P"),
        ("macro_recall", "Macro R"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
    ]
    x = np.arange(len(metric_keys))
    width = 0.25

    if "baseline" in svm_rows and "balanced" in svm_rows:
        base_vals = [float(svm_rows["baseline"][k]) * 100 for k, _ in metric_keys]
        bal_vals = [float(svm_rows["balanced"][k]) * 100 for k, _ in metric_keys]
        cnn_vals = [cnn_metrics[k] * 100 for k, _ in metric_keys]

        b1 = ax1.bar(x - width, base_vals, width, label="SVM Baseline", color="#94A3B8")
        b2 = ax1.bar(x, bal_vals, width, label="SVM Balanced", color="#3B82F6")
        b3 = ax1.bar(x + width, cnn_vals, width, label="TrafficSignCNN (Ours)", color="#10B981")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    else:
        cnn_vals = [cnn_metrics[k] * 100 for k, _ in metric_keys]
        ax1.bar(x, cnn_vals, 0.45, label="TrafficSignCNN", color="#10B981")

    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in metric_keys])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Điểm (%)")
    ax1.set_title("Chỉ số phân loại trên 802 crop Validation (clean_v1)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    group_labels = [g["group"] for g in cnn_groups]
    gx = np.arange(len(group_labels))
    cnn_gf1 = [float(g["cnn_macro_f1"]) * 100 for g in cnn_groups]
    if svm_groups:
        base_gf1 = [float(svm_groups[g]["mean_f1_baseline"]) * 100 for g in group_labels]
        bal_gf1 = [float(svm_groups[g]["mean_f1_balanced"]) * 100 for g in group_labels]
        b1 = ax2.bar(gx - width, base_gf1, width, label="SVM Baseline", color="#94A3B8")
        b2 = ax2.bar(gx, bal_gf1, width, label="SVM Balanced", color="#3B82F6")
        b3 = ax2.bar(gx + width, cnn_gf1, width, label="TrafficSignCNN", color="#10B981")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    else:
        ax2.bar(gx, cnn_gf1, 0.45, label="TrafficSignCNN", color="#10B981")

    ax2.set_xticks(gx)
    ax2.set_xticklabels(["Ít mẫu (<=10)", "Trung bình (11-30)", "Nhiều (>30)"])
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("Hiệu năng theo nhóm số lượng mẫu train")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def iou_xywh(candidate: dict[str, Any], gt: dict[str, Any]) -> float:
    x1, y1 = float(candidate["x"]), float(candidate["y"])
    x2, y2 = x1 + float(candidate["w"]), y1 + float(candidate["h"])
    iw = max(0.0, min(x2, gt["xmax"]) - max(x1, gt["xmin"]))
    ih = max(0.0, min(y2, gt["ymax"]) - max(y1, gt["ymin"]))
    inter = iw * ih
    cand_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    gt_area = (gt["xmax"] - gt["xmin"]) * (gt["ymax"] - gt["ymin"])
    union = cand_area + gt_area - inter
    return inter / union if union > 0 else 0.0


def run_stage6e_cnn_detection(
    cnn_classifier: Any,
    class_mapping: dict[int, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run frozen Stage 6E Candidate Generator + Background Gate + CNN on 355 val images."""
    thresholds = yaml.safe_load(HSV_FILE.read_text(encoding="utf-8"))
    gate_model = joblib.load(GATE_FILE)

    val_images = [
        row for row in read_csv(IMAGE_MANIFEST) if row["split"] == "val"
    ]
    if len(val_images) != EXPECTED_VAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_VAL_IMAGES} val images, found {len(val_images)}.")

    gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(DETECTION_MANIFEST):
        if row["split"] == "val":
            gt_by_image[row["filename"]].append({
                "class_id": int(row["class_id"]),
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
            })

    total_gt = sum(len(v) for v in gt_by_image.values())
    if total_gt != EXPECTED_VAL_GT:
        raise ValueError(f"Expected {EXPECTED_VAL_GT} val GT boxes, found {total_gt}.")

    total_tp = 0
    total_preds = 0
    per_class_tp: Counter[int] = Counter()
    per_class_pred: Counter[int] = Counter()
    per_class_gt: Counter[int] = Counter()

    timings = {
        "image_read": 0.0,
        "candidate_generator": 0.0,
        "feature_preprocessing": 0.0,
        "background_gate": 0.0,
        "cnn_classifier": 0.0,
        "total": 0.0,
    }

    for img_row in val_images:
        img_path = DATASET_DIR / img_row["image_path"]
        gt_boxes = gt_by_image[img_row["filename"]]
        for g in gt_boxes:
            per_class_gt[g["class_id"]] += 1

        t_all = time.perf_counter()
        t0 = time.perf_counter()
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        timings["image_read"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        candidates = find_candidates(frame, thresholds, **GENERATOR_OPTIONS)
        timings["candidate_generator"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        crops: list[np.ndarray] = []
        feat_rows: list[np.ndarray] = []
        for cand in candidates:
            x, y, w, h = int(cand["x"]), int(cand["y"]), int(cand["w"]), int(cand["h"])
            crop = frame[y : y + h, x : x + w]
            crops.append(crop)
            feat_rows.append(
                preprocess_for_svm(crop, size=GATE_FEATURE_SIZE, mode="rgb", blur=False, clahe=False)
            )
        timings["feature_preprocessing"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        if feat_rows:
            gate_scores = np.asarray(gate_model.decision_function(np.stack(feat_rows)), dtype=np.float64)
            keep_idx = np.flatnonzero(gate_scores >= GATE_THRESHOLD)
        else:
            keep_idx = np.empty(0, dtype=np.int64)
        timings["background_gate"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        detections: list[dict[str, Any]] = []
        if len(keep_idx):
            kept_crops = [crops[int(i)] for i in keep_idx]
            preds = cnn_classifier.predict_batch(kept_crops)
            for idx_pos, pred in zip(keep_idx, preds):
                cand = candidates[int(idx_pos)]
                detections.append({
                    "x": int(cand["x"]),
                    "y": int(cand["y"]),
                    "w": int(cand["w"]),
                    "h": int(cand["h"]),
                    "class_id": pred.class_id,
                    "score": pred.confidence,
                })
        timings["cnn_classifier"] += time.perf_counter() - t0
        timings["total"] += time.perf_counter() - t_all

        # Greedy 1-to-1 class-aware IoU >= 0.5 matching (identical to Stage 6E)
        total_preds += len(detections)
        for d in detections:
            per_class_pred[d["class_id"]] += 1

        used_gt: set[int] = set()
        ordered = sorted(
            range(len(detections)),
            key=lambda i: (float(detections[i]["score"]), -i),
            reverse=True,
        )
        for det_idx in ordered:
            det = detections[det_idx]
            cid = det["class_id"]
            best_iou = 0.0
            best_gt = -1
            for gt_idx, gt in enumerate(gt_boxes):
                if gt_idx in used_gt or gt["class_id"] != cid:
                    continue
                ov = iou_xywh(det, gt)
                if ov > best_iou:
                    best_iou = ov
                    best_gt = gt_idx
            if best_gt >= 0 and best_iou >= IOU_THRESHOLD:
                used_gt.add(best_gt)
                total_tp += 1
                per_class_tp[cid] += 1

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

    n_img = len(val_images)
    summary = {
        "images": n_img,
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
        "mean_seconds_per_image": timings["total"] / n_img,
        "fps": n_img / timings["total"] if timings["total"] > 0 else 0.0,
        "timings_per_image": {k: v / n_img for k, v in timings.items()},
    }
    return summary, per_class_rows


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    if not args.eval_only and not args.force and (MODEL_OUT_DIR.exists() or REPORT_OUT_DIR.exists()):
        existing = [str(p) for p in (MODEL_OUT_DIR, REPORT_OUT_DIR) if p.exists()]
        raise FileExistsError("Outputs already exist (use --force to overwrite):\n" + "\n".join(existing))

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    paths, labels, class_mapping, train_counts = verify_and_load_data()
    present_val_classes = sorted(set(labels["val"]))

    weights_path = MODEL_OUT_DIR / "best.pt"
    history_path = MODEL_OUT_DIR / "history.csv"
    model = TrafficSignCNN(num_classes=len(CLASS_IDS), dropout=0.3).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    if args.eval_only:
        if not weights_path.is_file() or not history_path.is_file():
            raise FileNotFoundError(f"--eval-only requires {weights_path} and {history_path}")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        best_epoch = int(ckpt["best_epoch"])
        history = [
            {
                "epoch": int(r["epoch"]),
                "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]),
                "val_accuracy": float(r["val_accuracy"]),
                "val_macro_precision": float(r["val_macro_precision"]),
                "val_macro_recall": float(r["val_macro_recall"]),
                "val_macro_f1": float(r["val_macro_f1"]),
                "val_weighted_f1": float(r["val_weighted_f1"]),
                "lr": float(r["lr"]),
                "epoch_seconds": float(r["epoch_seconds"]),
            }
            for r in read_csv(history_path)
        ]
        training_seconds = sum(r["epoch_seconds"] for r in history)
        print(f"Loaded existing checkpoint best.pt (best_epoch={best_epoch}, recorded train_time={training_seconds:.1f}s)")
    else:
        train_dataset = TrafficSignCropDataset(
            paths["train"], labels["train"], transform=build_train_transform(CNN_IMAGE_SIZE), preload=True
        )
        val_dataset = TrafficSignCropDataset(
            paths["val"], labels["val"], transform=build_eval_transform(CNN_IMAGE_SIZE), preload=True
        )

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

        # Smoothed inverse class weights so rare classes get higher gradient importance
        max_count = max(train_counts.values())
        raw_weights = torch.tensor(
            [(max_count / train_counts[cid]) ** 0.35 for cid in CLASS_IDS],
            dtype=torch.float32,
            device=device,
        )
        class_weights = raw_weights / raw_weights.mean()

        criterion_train = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        criterion_eval = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

        history = []
        best_score = (-1.0, -1.0)
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None

        print(f"Training TrafficSignCNN ({param_count:,} params) for {args.epochs} epochs on {len(train_dataset)} crops...")
        train_start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            ep_start = time.perf_counter()
            model.train()
            running_loss = 0.0
            seen = 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion_train(logits, yb)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(yb)
                seen += len(yb)
            scheduler.step()

            train_loss = running_loss / max(1, seen)
            val_loss, val_m, _, _ = evaluate_crops(model, val_loader, device, present_val_classes, criterion_eval)
            ep_sec = time.perf_counter() - ep_start

            score = (val_m["macro_f1"], val_m["accuracy"])
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_m["accuracy"],
                "val_macro_precision": val_m["macro_precision"],
                "val_macro_recall": val_m["macro_recall"],
                "val_macro_f1": val_m["macro_f1"],
                "val_weighted_f1": val_m["weighted_f1"],
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_seconds": ep_sec,
            }
            history.append(row)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
                f"| acc={val_m['accuracy']:.4f} | macro_f1={val_m['macro_f1']:.4f} | {ep_sec:.1f}s"
            )

        training_seconds = time.perf_counter() - train_start
        assert best_state is not None

        # Save model bundle
        torch.save(
            {
                "model_state_dict": best_state,
                "num_classes": len(CLASS_IDS),
                "best_epoch": best_epoch,
                "architecture": "TrafficSignCNN",
                "image_size": CNN_IMAGE_SIZE,
            },
            weights_path,
        )
        write_csv(
            history_path,
            history,
            list(history[0].keys()),
        )
        mapping_payload = {
            "dataset_version": "clean_v1",
            "class_count": len(CLASS_IDS),
            "classes": [
                {
                    "class_id": cid,
                    "name_vi": class_mapping[cid]["name_vi"],
                    "name_en": class_mapping[cid]["name_en"],
                }
                for cid in CLASS_IDS
            ],
        }
        (MODEL_OUT_DIR / "class_mapping.json").write_text(
            json.dumps(mapping_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        prep_cfg = {
            "name": "rgb_64_cnn_normalized",
            "size": CNN_IMAGE_SIZE,
            "mode": "rgb",
            "input_color_order": "BGR",
            "color_space": "RGB",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "horizontal_flip": False,
        }
        (MODEL_OUT_DIR / "preprocessing_config.json").write_text(
            json.dumps(prep_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # Reload model cleanly from disk to verify inference timing & predictions
    cnn_clf = load_cnn_model(MODEL_OUT_DIR, device=device)
    val_bgr_crops = [cv2.imread(str(p)) for p in paths["val"]]
    inf_start = time.perf_counter()
    val_preds = []
    for i in range(0, len(val_bgr_crops), args.batch_size):
        batch_preds = cnn_clf.predict_batch(val_bgr_crops[i : i + args.batch_size])
        val_preds.extend(p.class_id for p in batch_preds)
    inference_seconds = time.perf_counter() - inf_start

    y_true = np.asarray(labels["val"], dtype=np.int64)
    y_pred = np.asarray(val_preds, dtype=np.int64)
    cnn_metrics = compute_classification_metrics(y_true, y_pred, present_val_classes)

    # Per-class classification report (52 classes)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, zero_division=0
    )
    per_class_rows: list[dict[str, Any]] = []
    for idx, cid in enumerate(CLASS_IDS):
        sup = int(sup_cls[idx])
        per_class_rows.append({
            "class_id": cid,
            "name_vi": class_mapping[cid]["name_vi"],
            "name_en": class_mapping[cid]["name_en"],
            "train_crops": train_counts[cid],
            "val_support": sup,
            "precision": float(p_cls[idx]) if sup > 0 else "N/A",
            "recall": float(r_cls[idx]) if sup > 0 else "N/A",
            "f1": float(f1_cls[idx]) if sup > 0 else "N/A",
        })
    write_csv(
        REPORT_OUT_DIR / "classification_report.csv",
        per_class_rows,
        ["class_id", "name_vi", "name_en", "train_crops", "val_support", "precision", "recall", "f1"],
    )

    # Few-shot group breakdown (same thresholds as Stage 6C.1)
    fewshot_rows: list[dict[str, Any]] = []
    for gname, low, high in RARE_GROUPS:
        group_cids = [cid for cid in CLASS_IDS if low <= train_counts[cid] <= high]
        val_cids = [cid for cid in group_cids if cid in present_val_classes]
        fewshot_rows.append({
            "group": gname,
            "total_classes": len(group_cids),
            "val_classes_with_gt": len(val_cids),
            "cnn_macro_recall": float(np.mean([r_cls[c] for c in val_cids])),
            "cnn_macro_f1": float(np.mean([f1_cls[c] for c in val_cids])),
        })
    write_csv(
        REPORT_OUT_DIR / "few_shot_group_metrics.csv",
        fewshot_rows,
        ["group", "total_classes", "val_classes_with_gt", "cnn_macro_recall", "cnn_macro_f1"],
    )

    # Confusion matrix & top confusions
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    cm_rows = []
    for cid in CLASS_IDS:
        row = {"true_class_id": cid}
        for pred_cid in CLASS_IDS:
            row[f"pred_{pred_cid}"] = int(cm[cid, pred_cid])
        cm_rows.append(row)
    write_csv(
        REPORT_OUT_DIR / "confusion_matrix_cnn.csv",
        cm_rows,
        ["true_class_id", *[f"pred_{c}" for c in CLASS_IDS]],
    )
    confusions = []
    for i in CLASS_IDS:
        for j in CLASS_IDS:
            if i != j and cm[i, j] > 0:
                confusions.append({
                    "true_class_id": i,
                    "true_name_en": class_mapping[i]["name_en"],
                    "pred_class_id": j,
                    "pred_name_en": class_mapping[j]["name_en"],
                    "count": int(cm[i, j]),
                })
    confusions.sort(key=lambda r: r["count"], reverse=True)
    write_csv(
        REPORT_OUT_DIR / "top_confusions.csv",
        confusions[:30],
        ["true_class_id", "true_name_en", "pred_class_id", "pred_name_en", "count"],
    )

    # End-to-End detection using frozen Stage 6E Candidate Generator + Gate + CNN
    print("Running Stage 6E Candidate Generator + Background Gate + CNN on 355 validation images...")
    e2e_summary, e2e_per_class = run_stage6e_cnn_detection(cnn_clf, class_mapping)
    write_csv(
        REPORT_OUT_DIR / "e2e_detection_per_class.csv",
        e2e_per_class,
        ["class_id", "name_vi", "gt_count", "pred_count", "tp", "precision", "recall", "f1"],
    )
    write_csv(
        REPORT_OUT_DIR / "e2e_detection_metrics.csv",
        [
            {
                "configuration": "Stage6E_CNN",
                "description": "Candidate Generator + Background Gate + TrafficSignCNN",
                **{k: v for k, v in e2e_summary.items() if k != "timings_per_image"},
            }
        ],
        [
            "configuration", "description", "images", "gt_boxes", "predictions",
            "tp", "fp", "fn", "precision_micro", "recall_micro", "f1_micro",
            "precision_macro", "recall_macro", "f1_macro", "mean_seconds_per_image", "fps",
        ],
    )

    # Generate plots
    plot_training_curves(history, REPORT_OUT_DIR / "training_curves.png")
    plot_confusion_matrix(
        cm,
        REPORT_OUT_DIR / "confusion_matrix_cnn.png",
        f"Confusion Matrix — TrafficSignCNN trên clean_v1 validation (Acc={cnn_metrics['accuracy']*100:.2f}%)",
    )
    plot_cnn_vs_svm_metrics(cnn_metrics, fewshot_rows, REPORT_OUT_DIR / "metrics_and_rare_class_cnn.png")

    # Save metadata JSON
    weights_bytes = weights_path.stat().st_size
    weights_sha = sha256_file(weights_path)
    metadata = {
        "stage": "stage8_cnn",
        "dataset_version": "clean_v1",
        "architecture": "TrafficSignCNN",
        "device_trained": str(device),
        "param_count": param_count,
        "weights_size_bytes": weights_bytes,
        "weights_sha256": weights_sha,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "training_seconds": training_seconds,
        "inference_val_crops_seconds": inference_seconds,
        "inference_crops_per_second": len(val_bgr_crops) / inference_seconds,
        "classification_metrics": cnn_metrics,
        "e2e_detection_metrics": e2e_summary,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (MODEL_OUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Save summary Markdown report
    report_lines = [
        "# Stage 8 — TrafficSignCNN trên clean_v1",
        "",
        f"- **Thiết bị huấn luyện:** `{device}`",
        f"- **Kiến trúc:** `TrafficSignCNN` ({param_count:,} tham số, `{weights_bytes / (1024**2):.2f} MiB`, SHA-256 `{weights_sha[:16]}...`)",
        f"- **Huấn luyện:** {args.epochs} epochs, batch size {args.batch_size}, AdamW (lr={args.lr}), CosineAnnealingLR, best checkpoint tại **Epoch {best_epoch}**",
        f"- **Thời gian huấn luyện:** `{training_seconds:.2f}s` ({training_seconds/60:.2f} phút)",
        f"- **Thời gian suy luận 802 validation crops:** `{inference_seconds:.3f}s` (`{len(val_bgr_crops)/inference_seconds:.1f} crops/s`, `{inference_seconds/len(val_bgr_crops)*1000:.2f} ms/crop`)",
        "",
        "## 1. Kết quả phân loại trên 802 validation crops (cùng chuẩn Stage 6C.1)",
        "",
        "| Metric | Giá trị |",
        "|---|---:|",
        f"| Accuracy | {cnn_metrics['accuracy']:.4f} |",
        f"| Macro Precision (43 lớp có GT) | {cnn_metrics['macro_precision']:.4f} |",
        f"| Macro Recall (43 lớp có GT) | {cnn_metrics['macro_recall']:.4f} |",
        f"| Macro F1 (43 lớp có GT) | {cnn_metrics['macro_f1']:.4f} |",
        f"| Weighted Precision | {cnn_metrics['weighted_precision']:.4f} |",
        f"| Weighted Recall | {cnn_metrics['weighted_recall']:.4f} |",
        f"| Weighted F1 | {cnn_metrics['weighted_f1']:.4f} |",
        "",
        "## 2. Kết quả theo nhóm số mẫu train",
        "",
        "| Nhóm train | Lớp có val GT | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for g in fewshot_rows:
        report_lines.append(
            f"| {g['group']} | {g['val_classes_with_gt']} | {g['cnn_macro_recall']:.4f} | {g['cnn_macro_f1']:.4f} |"
        )
    report_lines.extend([
        "",
        "## 3. Kết quả Detection End-to-End trên 355 ảnh validation (Candidate Gen + Gate + CNN, IoU >= 0.5)",
        "",
        "| Metric | Giá trị |",
        "|---|---:|",
        f"| Predictions / TP / FP / FN | {e2e_summary['predictions']} / {e2e_summary['tp']} / {e2e_summary['fp']} / {e2e_summary['fn']} |",
        f"| Micro Precision / Recall / F1 | {e2e_summary['precision_micro']:.4f} / {e2e_summary['recall_micro']:.4f} / {e2e_summary['f1_micro']:.4f} |",
        f"| Macro Precision / Recall / F1 (43 lớp) | {e2e_summary['precision_macro']:.4f} / {e2e_summary['recall_macro']:.4f} / {e2e_summary['f1_macro']:.4f} |",
        f"| Thời gian trung bình / ảnh | {e2e_summary['mean_seconds_per_image']:.4f}s ({e2e_summary['fps']:.2f} FPS) |",
        "",
        "## 4. Biểu đồ đã xuất",
        "",
        "- `training_curves.png`",
        "- `confusion_matrix_cnn.png`",
        "- `metrics_and_rare_class_cnn.png`",
    ])
    (REPORT_OUT_DIR / "stage8_cnn_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n=== DONE Stage 8 CNN ===")
    print(f"Best epoch: {best_epoch}/{args.epochs} | Val Accuracy: {cnn_metrics['accuracy']:.4f} | Macro-F1: {cnn_metrics['macro_f1']:.4f}")
    print(f"E2E Detection (CandGen+Gate+CNN): Micro P={e2e_summary['precision_micro']:.4f}, R={e2e_summary['recall_micro']:.4f}, F1={e2e_summary['f1_micro']:.4f}")
    print(f"Model saved to: {MODEL_OUT_DIR}")
    print(f"Reports & charts saved to: {REPORT_OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

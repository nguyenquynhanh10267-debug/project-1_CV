"""Evaluate YOLO11n and RT-DETR-L trained on clean_v2_aug against the fixed 355-image clean_v1 validation set."""

from __future__ import annotations

import sys
from pathlib import Path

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
    OUT_DIR,
    evaluate_ultralytics_detector_on_clean_val,
    read_csv,
    write_csv,
)


plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def load_class_mapping() -> dict[int, dict[str, str]]:
    mapping: dict[int, dict[str, str]] = {}
    for row in read_csv(CLASS_MAPPING_FILE):
        cid = int(row["class_id"])
        mapping[cid] = {"name_vi": row["name_vi"], "name_en": row["name_en"]}
    return mapping


def main() -> None:
    class_mapping = load_class_mapping()
    v1_summary = pd.read_csv(OUT_DIR / "model_comparison_summary.csv")

    yolo_v2_dir = ROOT / "models" / "yolo" / "clean_v2_aug" / "yolo11n"
    rtdetr_v2_dir = ROOT / "models" / "rtdetr" / "clean_v2_aug" / "rtdetr_l"

    print("Evaluating YOLO11n (clean_v2_aug) on 355 clean_v1 val images...")
    yolo_v2_metrics, yolo_v2_per_class = evaluate_ultralytics_detector_on_clean_val(
        YOLO,
        yolo_v2_dir / "weights" / "best.pt",
        yolo_v2_dir / "results.csv",
        class_mapping,
    )
    write_csv(
        OUT_DIR / "yolo_clean_v2_aug_val_per_class.csv",
        yolo_v2_per_class,
        list(yolo_v2_per_class[0].keys()),
    )

    print("Evaluating RT-DETR-L (clean_v2_aug) on 355 clean_v1 val images...")
    rtdetr_v2_metrics, rtdetr_v2_per_class = evaluate_ultralytics_detector_on_clean_val(
        RTDETR,
        rtdetr_v2_dir / "weights" / "best.pt",
        rtdetr_v2_dir / "results.csv",
        class_mapping,
    )
    write_csv(
        OUT_DIR / "rtdetr_clean_v2_aug_val_per_class.csv",
        rtdetr_v2_per_class,
        list(rtdetr_v2_per_class[0].keys()),
    )

    yolo_v1 = v1_summary[v1_summary["short_name"] == "YOLO11n"].iloc[0]
    rtdetr_v1 = v1_summary[v1_summary["short_name"] == "RT-DETR-L"].iloc[0]

    comp_rows = [
        {
            "model": "YOLO11n (clean_v1)",
            "dataset": "clean_v1",
            "tp": int(yolo_v1["e2e_tp"]),
            "fp": int(yolo_v1["e2e_fp"]),
            "fn": int(yolo_v1["e2e_fn"]),
            "precision_micro": float(yolo_v1["e2e_precision_micro"]),
            "recall_micro": float(yolo_v1["e2e_recall_micro"]),
            "f1_micro": float(yolo_v1["e2e_f1_micro"]),
            "f1_macro": float(yolo_v1["e2e_f1_macro"]),
            "map50": float(yolo_v1["ultralytics_map50"]),
            "map50_95": float(yolo_v1["ultralytics_map50_95"]),
        },
        {
            "model": "YOLO11n (clean_v2_aug)",
            "dataset": "clean_v2_aug",
            "tp": yolo_v2_metrics["tp"],
            "fp": yolo_v2_metrics["fp"],
            "fn": yolo_v2_metrics["fn"],
            "precision_micro": yolo_v2_metrics["precision_micro"],
            "recall_micro": yolo_v2_metrics["recall_micro"],
            "f1_micro": yolo_v2_metrics["f1_micro"],
            "f1_macro": yolo_v2_metrics["f1_macro"],
            "map50": yolo_v2_metrics["ultralytics_best_map50"],
            "map50_95": yolo_v2_metrics["ultralytics_best_map50_95"],
        },
        {
            "model": "RT-DETR-L (clean_v1)",
            "dataset": "clean_v1",
            "tp": int(rtdetr_v1["e2e_tp"]),
            "fp": int(rtdetr_v1["e2e_fp"]),
            "fn": int(rtdetr_v1["e2e_fn"]),
            "precision_micro": float(rtdetr_v1["e2e_precision_micro"]),
            "recall_micro": float(rtdetr_v1["e2e_recall_micro"]),
            "f1_micro": float(rtdetr_v1["e2e_f1_micro"]),
            "f1_macro": float(rtdetr_v1["e2e_f1_macro"]),
            "map50": float(rtdetr_v1["ultralytics_map50"]),
            "map50_95": float(rtdetr_v1["ultralytics_map50_95"]),
        },
        {
            "model": "RT-DETR-L (clean_v2_aug)",
            "dataset": "clean_v2_aug",
            "tp": rtdetr_v2_metrics["tp"],
            "fp": rtdetr_v2_metrics["fp"],
            "fn": rtdetr_v2_metrics["fn"],
            "precision_micro": rtdetr_v2_metrics["precision_micro"],
            "recall_micro": rtdetr_v2_metrics["recall_micro"],
            "f1_micro": rtdetr_v2_metrics["f1_micro"],
            "f1_macro": rtdetr_v2_metrics["f1_macro"],
            "map50": rtdetr_v2_metrics["ultralytics_best_map50"],
            "map50_95": rtdetr_v2_metrics["ultralytics_best_map50_95"],
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "clean_v1_vs_v2_aug_summary.csv", index=False, encoding="utf-8-sig")

    # Plot comparison chart
    metrics_to_plot = ["precision_micro", "recall_micro", "f1_micro", "f1_macro", "map50", "map50_95"]
    labels = ["Micro-P", "Micro-R", "Micro-F1", "Macro-F1", "mAP@50", "mAP@50-95"]
    x = np.arange(len(metrics_to_plot))
    width = 0.20
    colors = ["#93C5FD", "#2563EB", "#F9A8D4", "#DB2777"]

    fig, ax = plt.subplots(figsize=(13, 6), dpi=160)
    for idx, row in comp_df.iterrows():
        vals = [row[m] * 100.0 for m in metrics_to_plot]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=row["model"], color=colors[idx])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Điểm số (%)", fontsize=11)
    ax.set_ylim(0, 102)
    ax.set_title("Đối chiếu hiệu năng trước (clean_v1) vs sau tăng cường dữ liệu (clean_v2_aug)\nTrên cùng tập Validation cố định (355 ảnh, 805 biển báo, conf=0.25, IoU≥0.5)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_clean_v1_vs_v2_aug_comparison.png")
    plt.close(fig)

    print("\n=== SUMMARY: clean_v1 vs clean_v2_aug ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()

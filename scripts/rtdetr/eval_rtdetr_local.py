"""Stage 10 — Local evaluation, plotting, and 5-model comparison updater for RT-DETR-L."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from ultralytics import RTDETR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
COMPARE_DIR = ROOT / "scripts" / "comparison"
if str(COMPARE_DIR) not in sys.path:
    sys.path.insert(0, str(COMPARE_DIR))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from compare_all_models import (  # noqa: E402
    CLASS_MAPPING_FILE,
    RTDETR_DIR,
    RTDETR_RESULTS_CSV,
    RTDETR_WEIGHTS,
    evaluate_ultralytics_detector_on_clean_val,
    read_csv,
    write_csv,
)

REPORT_OUT_DIR = ROOT / "reports" / "stage10_rtdetr"


def auto_locate_downloaded_artifacts() -> None:
    """Move best.pt / results.csv / args.yaml from root or RTDETR_DIR into standard paths if needed."""
    (RTDETR_DIR / "weights").mkdir(parents=True, exist_ok=True)
    if not RTDETR_WEIGHTS.is_file():
        for cand in (RTDETR_DIR / "best.pt", ROOT / "best.pt"):
            if cand.is_file():
                shutil.move(str(cand), str(RTDETR_WEIGHTS))
                print(f"Đã chuyển {cand} -> {RTDETR_WEIGHTS}")
                break
    for fname in ("results.csv", "args.yaml", "hpo_results.csv"):
        dest = RTDETR_DIR / fname
        root_cand = ROOT / fname
        if not dest.is_file() and root_cand.is_file():
            shutil.move(str(root_cand), str(dest))
            print(f"Đã chuyển {root_cand} -> {dest}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_rtdetr_training_curves(results_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    for col, lbl, color in [
        ("train/giou_loss", "Train GIoU/Box Loss", "#2563EB"),
        ("train/box_loss", "Train Box Loss", "#2563EB"),
        ("train/cls_loss", "Train Cls Loss", "#7C3AED"),
        ("val/giou_loss", "Val GIoU/Box Loss", "#DC2626"),
        ("val/box_loss", "Val Box Loss", "#DC2626"),
        ("val/cls_loss", "Val Cls Loss", "#F59E0B"),
    ]:
        if col in df.columns:
            ax1.plot(epochs, df[col], label=lbl, color=color, linewidth=1.8)
    ax1.set_title("Quá trình giảm Loss qua từng Epoch (RT-DETR-L)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    for col, lbl, color in [
        ("metrics/mAP50(B)", "mAP@0.5 (%)", "#059669"),
        ("metrics/mAP50-95(B)", "mAP@0.5:0.95 (%)", "#D97706"),
        ("metrics/precision(B)", "Precision (%)", "#2563EB"),
        ("metrics/recall(B)", "Recall (%)", "#EC4899"),
    ]:
        if col in df.columns:
            ax2.plot(epochs, df[col] * 100, label=lbl, color=color, linewidth=1.8)
    best_idx = df["metrics/mAP50(B)"].idxmax()
    best_ep = int(df.loc[best_idx, "epoch"])
    best_map = float(df.loc[best_idx, "metrics/mAP50(B)"]) * 100
    ax2.scatter([best_ep], [best_map], color="#059669", s=70, zorder=5, label=f"Best mAP@0.5 (Ep {best_ep}: {best_map:.2f}%)")
    ax2.set_title("Chỉ số Validation qua từng Epoch (RT-DETR-L)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Phần trăm (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    auto_locate_downloaded_artifacts()
    if not RTDETR_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"Chưa tìm thấy trọng số RT-DETR tại {RTDETR_WEIGHTS}.\n"
            "Hãy chạy notebooks/stage10_rtdetr_colab.ipynb trên Google Colab GPU, tải best.pt, results.csv, args.yaml "
            "về thư mục dự án (hoặc vào models/rtdetr/clean_v1/rtdetr_l/) rồi chạy lại script này."
        )

    REPORT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    class_mapping = {
        int(r["class_id"]): {
            "class_id": int(r["class_id"]),
            "name_vi": r["name_vi"],
            "name_en": r["name_en"],
        }
        for r in read_csv(CLASS_MAPPING_FILE)
    }

    print("Đang đánh giá RT-DETR-L trên 355 ảnh clean_v1 validation...")
    summary, per_class = evaluate_ultralytics_detector_on_clean_val(
        RTDETR, RTDETR_WEIGHTS, RTDETR_RESULTS_CSV, class_mapping
    )
    write_csv(
        REPORT_OUT_DIR / "e2e_detection_per_class.csv",
        per_class,
        ["class_id", "name_vi", "gt_count", "pred_count", "tp", "precision", "recall", "f1"],
    )

    if RTDETR_RESULTS_CSV.is_file():
        plot_rtdetr_training_curves(RTDETR_RESULTS_CSV, REPORT_OUT_DIR / "training_curves.png")

    hpo_section = ""
    hpo_csv = RTDETR_DIR / "hpo_results.csv"
    if hpo_csv.is_file():
        hpo_df = pd.read_csv(hpo_csv)
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
        x = list(range(len(hpo_df)))
        b1 = ax.bar([i - 0.18 for i in x], hpo_df["mAP50"] * 100, width=0.34, label="mAP@0.5 (%)", color="#10B981")
        b2 = ax.bar([i + 0.18 for i in x], hpo_df["mAP50_95"] * 100, width=0.34, label="mAP@0.5:0.95 (%)", color="#8B5CF6")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels(hpo_df["trial"], rotation=8)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Phần trăm (%)")
        ax.set_title("Kết quả Tinh chỉnh Siêu tham số (HPO) cho RT-DETR-L")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORT_OUT_DIR / "hpo_comparison.png", bbox_inches="tight")
        plt.close(fig)

        rows_md = "\n".join(
            f"| `{r['trial']}` | {int(r['best_epoch'])} | {float(r['precision'])*100:.2f}% | "
            f"{float(r['recall'])*100:.2f}% | **{float(r['mAP50'])*100:.2f}%** | **{float(r['mAP50_95'])*100:.2f}%** | {float(r['time_seconds']):.1f}s |"
            for _, r in hpo_df.iterrows()
        )
        hpo_section = (
            "\n## Kết quả Tinh chỉnh Siêu tham số (Giai đoạn 1 — HPO Screening)\n\n"
            "| Trial | Best Epoch | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Thời gian |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
            f"{rows_md}\n"
        )

    w_sha = sha256_file(RTDETR_WEIGHTS)
    report = f"""# Stage 10 — RT-DETR-L (Vision Transformer Detector) trên clean_v1

- **Weights (`best.pt`):** `models/rtdetr/clean_v1/rtdetr_l/weights/best.pt` (`{summary['weights_size_bytes'] / (1024**2):.2f} MiB`, `{summary['param_count']:,}` tham số, SHA-256 `{w_sha[:16]}...`)
- **Best Epoch (Colab T4):** {summary['best_epoch']}/{summary['completed_epochs']} (thời gian train `{summary['train_seconds_t4']:.1f}s` ≈ `{summary['train_seconds_t4']/60:.1f}` phút)
- **Ultralytics Validation Metrics:** **mAP@0.5 = {summary['ultralytics_best_map50']*100:.2f}%**, **mAP@0.5:0.95 = {summary['ultralytics_best_map50_95']*100:.2f}%** (Precision {summary['ultralytics_best_precision']*100:.2f}%, Recall {summary['ultralytics_best_recall']*100:.2f}%)
{hpo_section}
## Kết quả Detection End-to-End đồng nhất Stage 6E (355 ảnh, 805 GT boxes, IoU >= 0.5, `conf=0.25`)

| Metric | Giá trị |
|---|---:|
| Predictions / TP / FP / FN | {summary['predictions']} / {summary['tp']} / {summary['fp']} / {summary['fn']} |
| Micro Precision / Recall / F1 | {summary['precision_micro']:.4f} / {summary['recall_micro']:.4f} / {summary['f1_micro']:.4f} |
| Macro Precision / Recall / F1 (43 lớp) | {summary['precision_macro']:.4f} / {summary['recall_macro']:.4f} / {summary['f1_macro']:.4f} |
| Tốc độ suy luận trên CPU | {summary['mean_seconds_per_image_cpu']*1000:.1f} ms/ảnh ({summary['fps_cpu']:.2f} FPS) |
"""
    (REPORT_OUT_DIR / "stage10_rtdetr_report.md").write_text(report, encoding="utf-8")
    print(f"Đã lưu báo cáo RT-DETR tại: {REPORT_OUT_DIR / 'stage10_rtdetr_report.md'}")

    print("Đang cập nhật toàn bộ biểu đồ so sánh 5 mô hình trong reports/comparison/...")
    subprocess.run([sys.executable, str(COMPARE_DIR / "compare_all_models.py")], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

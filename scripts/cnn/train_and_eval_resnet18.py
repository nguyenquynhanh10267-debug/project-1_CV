"""Stage 9 — Fine-tune and evaluate Pretrained ResNet18 on clean_v1 (classification + Stage 6E pipeline)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
SCRIPTS_CNN_DIR = Path(__file__).resolve().parent
for _path in (SRC_DIR, SCRIPTS_CNN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from cnn.dataset import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrafficSignCropDataset,
    build_eval_transform,
    build_train_transform,
)
from cnn.resnet18 import (  # noqa: E402
    RESNET18_IMAGE_SIZE,
    build_resnet18,
    load_resnet18_model,
)
from train_and_eval_cnn import (  # noqa: E402
    CLASS_IDS,
    RARE_GROUPS,
    SVM_COMPARE_FILE,
    SVM_FEWSHOT_FILE,
    compute_classification_metrics,
    evaluate_crops,
    plot_confusion_matrix,
    plot_training_curves,
    read_csv,
    run_stage6e_cnn_detection,
    set_seed,
    sha256_file,
    verify_and_load_data,
    write_csv,
)


MODEL_OUT_DIR = ROOT / "models" / "resnet18" / "clean_v1"
REPORT_OUT_DIR = ROOT / "reports" / "stage9_resnet18"
CNN_META_FILE = ROOT / "models" / "cnn" / "clean_v1" / "metadata.json"
CNN_FEWSHOT_FILE = ROOT / "reports" / "stage8_cnn" / "few_shot_group_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Pretrained ResNet18 on clean_v1.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--backbone-lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing best.pt without retraining.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing model/report outputs.")
    return parser.parse_args()


def plot_resnet_vs_baselines(
    resnet_metrics: dict[str, float],
    resnet_groups: list[dict[str, Any]],
    out_path: Path,
) -> None:
    svm_rows = {row["model"]: row for row in read_csv(SVM_COMPARE_FILE)} if SVM_COMPARE_FILE.is_file() else {}
    svm_groups = (
        {row["train_frequency_group"]: row for row in read_csv(SVM_FEWSHOT_FILE)}
        if SVM_FEWSHOT_FILE.is_file()
        else {}
    )
    cnn_meta = json.loads(CNN_META_FILE.read_text(encoding="utf-8")) if CNN_META_FILE.is_file() else None
    cnn_groups = (
        {row["group"]: row for row in read_csv(CNN_FEWSHOT_FILE)}
        if CNN_FEWSHOT_FILE.is_file()
        else {}
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=160)
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro P"),
        ("macro_recall", "Macro R"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
    ]
    x = np.arange(len(metric_keys))
    w = 0.25

    series_cls: list[tuple[str, list[float], str]] = []
    if "balanced" in svm_rows:
        series_cls.append(("SVM Balanced", [float(svm_rows["balanced"][k]) * 100 for k, _ in metric_keys], "#3B82F6"))
    if cnn_meta is not None:
        cm_m = cnn_meta["classification_metrics"]
        series_cls.append(("TrafficSignCNN", [float(cm_m[k]) * 100 for k, _ in metric_keys], "#10B981"))
    series_cls.append(("ResNet18 (Pretrained)", [resnet_metrics[k] * 100 for k, _ in metric_keys], "#8B5CF6"))

    n_s = len(series_cls)
    for idx, (lbl, vals, col) in enumerate(series_cls):
        offset = (idx - (n_s - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metric_keys])
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Điểm (%)")
    ax1.set_title("So sánh phân loại 802 crop Validation (clean_v1)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    group_labels = [g["group"] for g in resnet_groups]
    gx = np.arange(len(group_labels))
    series_grp: list[tuple[str, list[float], str]] = []
    if svm_groups:
        series_grp.append(("SVM Balanced", [float(svm_groups[g]["mean_f1_balanced"]) * 100 for g in group_labels], "#3B82F6"))
    if cnn_groups:
        series_grp.append(("TrafficSignCNN", [float(cnn_groups[g]["cnn_macro_f1"]) * 100 for g in group_labels], "#10B981"))
    series_grp.append(("ResNet18 (Pretrained)", [float(g["resnet18_macro_f1"]) * 100 for g in resnet_groups], "#8B5CF6"))

    n_g = len(series_grp)
    for idx, (lbl, vals, col) in enumerate(series_grp):
        offset = (idx - (n_g - 1) / 2.0) * w
        bars = ax2.bar(gx + offset, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

    ax2.set_xticks(gx)
    ax2.set_xticklabels(["Ít mẫu (<=10)", "Trung bình (11-30)", "Nhiều (>30)"])
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("Hiệu năng theo nhóm số lượng mẫu train")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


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

    if args.eval_only:
        if not weights_path.is_file() or not history_path.is_file():
            raise FileNotFoundError(f"--eval-only requires {weights_path} and {history_path}")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        best_epoch = int(ckpt["best_epoch"])
        model = build_resnet18(num_classes=len(CLASS_IDS), pretrained=False).to(device)
        param_count = sum(p.numel() for p in model.parameters())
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
    else:
        train_dataset = TrafficSignCropDataset(
            paths["train"],
            labels["train"],
            transform=build_train_transform(RESNET18_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD),
            preload=True,
        )
        val_dataset = TrafficSignCropDataset(
            paths["val"],
            labels["val"],
            transform=build_eval_transform(RESNET18_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD),
            preload=True,
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

        max_count = max(train_counts.values())
        raw_weights = torch.tensor(
            [(max_count / train_counts[cid]) ** 0.35 for cid in CLASS_IDS],
            dtype=torch.float32,
            device=device,
        )
        class_weights = raw_weights / raw_weights.mean()

        model = build_resnet18(num_classes=len(CLASS_IDS), pretrained=True, dropout=0.25).to(device)
        param_count = sum(p.numel() for p in model.parameters())

        backbone_params = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
        head_params = list(model.fc.parameters())

        criterion_train = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        criterion_eval = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.backbone_lr},
                {"params": head_params, "lr": args.head_lr},
            ],
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        history = []
        best_score = (-1.0, -1.0)
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None

        print(f"Fine-tuning ResNet18 ({param_count:,} params, {RESNET18_IMAGE_SIZE}x{RESNET18_IMAGE_SIZE}) for {args.epochs} epochs...")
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

        torch.save(
            {
                "model_state_dict": best_state,
                "num_classes": len(CLASS_IDS),
                "best_epoch": best_epoch,
                "architecture": "ResNet18",
                "pretrained": "ImageNet1K_V1",
                "image_size": RESNET18_IMAGE_SIZE,
            },
            weights_path,
        )
        write_csv(history_path, history, list(history[0].keys()))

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
            "name": "rgb_96_resnet18_imagenet",
            "size": RESNET18_IMAGE_SIZE,
            "mode": "rgb",
            "input_color_order": "BGR",
            "color_space": "RGB",
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "horizontal_flip": False,
        }
        (MODEL_OUT_DIR / "preprocessing_config.json").write_text(
            json.dumps(prep_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # Reload from disk and run full evaluation
    resnet_clf = load_resnet18_model(MODEL_OUT_DIR, device=device)
    val_bgr_crops = [cv2.imread(str(p)) for p in paths["val"]]
    inf_start = time.perf_counter()
    val_preds = []
    for i in range(0, len(val_bgr_crops), args.batch_size):
        batch_preds = resnet_clf.predict_batch(val_bgr_crops[i : i + args.batch_size])
        val_preds.extend(p.class_id for p in batch_preds)
    inference_seconds = time.perf_counter() - inf_start

    y_true = np.asarray(labels["val"], dtype=np.int64)
    y_pred = np.asarray(val_preds, dtype=np.int64)
    resnet_metrics = compute_classification_metrics(y_true, y_pred, present_val_classes)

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

    fewshot_rows: list[dict[str, Any]] = []
    for gname, low, high in RARE_GROUPS:
        group_cids = [cid for cid in CLASS_IDS if low <= train_counts[cid] <= high]
        val_cids = [cid for cid in group_cids if cid in present_val_classes]
        fewshot_rows.append({
            "group": gname,
            "total_classes": len(group_cids),
            "val_classes_with_gt": len(val_cids),
            "resnet18_macro_recall": float(np.mean([r_cls[c] for c in val_cids])),
            "resnet18_macro_f1": float(np.mean([f1_cls[c] for c in val_cids])),
        })
    write_csv(
        REPORT_OUT_DIR / "few_shot_group_metrics.csv",
        fewshot_rows,
        ["group", "total_classes", "val_classes_with_gt", "resnet18_macro_recall", "resnet18_macro_f1"],
    )

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    cm_rows = []
    for cid in CLASS_IDS:
        row = {"true_class_id": cid}
        for pred_cid in CLASS_IDS:
            row[f"pred_{pred_cid}"] = int(cm[cid, pred_cid])
        cm_rows.append(row)
    write_csv(
        REPORT_OUT_DIR / "confusion_matrix_resnet18.csv",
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

    # Run Stage 6E detection pipeline (Candidate Generator + Background Gate + ResNet18)
    print("Running Stage 6E Candidate Generator + Background Gate + ResNet18 on 355 validation images...")
    e2e_summary, e2e_per_class = run_stage6e_cnn_detection(resnet_clf, class_mapping)
    write_csv(
        REPORT_OUT_DIR / "e2e_detection_per_class.csv",
        e2e_per_class,
        ["class_id", "name_vi", "gt_count", "pred_count", "tp", "precision", "recall", "f1"],
    )
    write_csv(
        REPORT_OUT_DIR / "e2e_detection_metrics.csv",
        [
            {
                "configuration": "Stage6E_ResNet18",
                "description": "Candidate Generator + Background Gate + ResNet18",
                **{k: v for k, v in e2e_summary.items() if k != "timings_per_image"},
            }
        ],
        [
            "configuration", "description", "images", "gt_boxes", "predictions",
            "tp", "fp", "fn", "precision_micro", "recall_micro", "f1_micro",
            "precision_macro", "recall_macro", "f1_macro", "mean_seconds_per_image", "fps",
        ],
    )

    plot_training_curves(history, REPORT_OUT_DIR / "training_curves.png")
    plot_confusion_matrix(
        cm,
        REPORT_OUT_DIR / "confusion_matrix_resnet18.png",
        f"Confusion Matrix — ResNet18 trên clean_v1 validation (Acc={resnet_metrics['accuracy']*100:.2f}%)",
    )
    plot_resnet_vs_baselines(resnet_metrics, fewshot_rows, REPORT_OUT_DIR / "metrics_and_rare_class_resnet18.png")

    weights_bytes = weights_path.stat().st_size
    weights_sha = sha256_file(weights_path)
    metadata = {
        "stage": "stage9_resnet18",
        "dataset_version": "clean_v1",
        "architecture": "ResNet18 (Pretrained ImageNet1K_V1)",
        "device_trained": str(device),
        "param_count": param_count,
        "weights_size_bytes": weights_bytes,
        "weights_sha256": weights_sha,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "image_size": RESNET18_IMAGE_SIZE,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "training_seconds": training_seconds,
        "inference_val_crops_seconds": inference_seconds,
        "inference_crops_per_second": len(val_bgr_crops) / inference_seconds,
        "classification_metrics": resnet_metrics,
        "e2e_detection_metrics": e2e_summary,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (MODEL_OUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report_lines = [
        "# Stage 9 — ResNet18 (Transfer Learning) trên clean_v1",
        "",
        f"- **Thiết bị huấn luyện:** `{device}`",
        f"- **Kiến trúc:** `ResNet18` pretrained ImageNet ({param_count:,} tham số, `{weights_bytes / (1024**2):.2f} MiB`, input `{RESNET18_IMAGE_SIZE}×{RESNET18_IMAGE_SIZE}`, SHA-256 `{weights_sha[:16]}...`)",
        f"- **Huấn luyện:** {args.epochs} epochs, batch size {args.batch_size}, AdamW (backbone lr={args.backbone_lr}, head lr={args.head_lr}), CosineAnnealingLR, best checkpoint tại **Epoch {best_epoch}**",
        f"- **Thời gian huấn luyện:** `{training_seconds:.2f}s` ({training_seconds/60:.2f} phút)",
        f"- **Thời gian suy luận 802 validation crops:** `{inference_seconds:.3f}s` (`{len(val_bgr_crops)/inference_seconds:.1f} crops/s`, `{inference_seconds/len(val_bgr_crops)*1000:.2f} ms/crop`)",
        "",
        "## 1. Kết quả phân loại trên 802 validation crops (cùng chuẩn Stage 6C.1)",
        "",
        "| Metric | Giá trị |",
        "|---|---:|",
        f"| Accuracy | {resnet_metrics['accuracy']:.4f} |",
        f"| Macro Precision (43 lớp có GT) | {resnet_metrics['macro_precision']:.4f} |",
        f"| Macro Recall (43 lớp có GT) | {resnet_metrics['macro_recall']:.4f} |",
        f"| Macro F1 (43 lớp có GT) | {resnet_metrics['macro_f1']:.4f} |",
        f"| Weighted Precision | {resnet_metrics['weighted_precision']:.4f} |",
        f"| Weighted Recall | {resnet_metrics['weighted_recall']:.4f} |",
        f"| Weighted F1 | {resnet_metrics['weighted_f1']:.4f} |",
        "",
        "## 2. Kết quả theo nhóm số mẫu train",
        "",
        "| Nhóm train | Lớp có val GT | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for g in fewshot_rows:
        report_lines.append(
            f"| {g['group']} | {g['val_classes_with_gt']} | {g['resnet18_macro_recall']:.4f} | {g['resnet18_macro_f1']:.4f} |"
        )
    report_lines.extend([
        "",
        "## 3. Kết quả Detection End-to-End trên 355 ảnh validation (Candidate Gen + Gate + ResNet18, IoU >= 0.5)",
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
        "- `confusion_matrix_resnet18.png`",
        "- `metrics_and_rare_class_resnet18.png`",
    ])
    (REPORT_OUT_DIR / "stage9_resnet18_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n=== DONE Stage 9 ResNet18 ===")
    print(f"Best epoch: {best_epoch}/{args.epochs} | Val Accuracy: {resnet_metrics['accuracy']:.4f} | Macro-F1: {resnet_metrics['macro_f1']:.4f}")
    print(f"E2E Detection (CandGen+Gate+ResNet18): Micro P={e2e_summary['precision_micro']:.4f}, R={e2e_summary['recall_micro']:.4f}, F1={e2e_summary['f1_micro']:.4f}")
    print(f"Model saved to: {MODEL_OUT_DIR}")
    print(f"Reports & charts saved to: {REPORT_OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

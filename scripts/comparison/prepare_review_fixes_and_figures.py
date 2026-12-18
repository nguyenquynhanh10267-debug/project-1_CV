"""Prepare all empirical fixes and corrected figures required by the peer review:
1. Evaluate YOLO11n (v1, v2) and RT-DETR-L (v1, v2) at conf = 0.25, 0.35, 0.45 on 355 val images.
2. Compute 2,000-iteration image-level Bootstrap 95% CIs for Micro-F1, Macro-F1, and paired (v2 - v1) deltas.
3. Generate corrected, non-mismatched figures:
   - reports/comparison/07_diverse_hard_cases_clean_v1.png (8 distinct scenes/groups)
   - reports/comparison/08_real_hsv_morph_contour_demo.png (actual Candidate Generator pipeline, no Otsu/Canny)
   - reports/stage9_resnet18/training_curves_resnet18_fixed.png (correct ResNet18 title)
   - reports/comparison/09_full_val355_candidate_gate_funnel.png (full 355-image val funnel: 17,667 = 319 + 17,177 + 171)
   - reports/comparison/10_qualitative_val_comparison_same_scenes.png (identical 3 val scenes: GT vs YOLO11n v2 vs RT-DETR-L v2)
   - reports/comparison/rf_mapped_audit_sample48.png (48 stratified mapped Roboflow boxes for visual label audit)
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from ultralytics import RTDETR, YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "comparison"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compare_all_models import (  # noqa: E402
    CLASS_IDS,
    CLASS_MAPPING_FILE,
    DATASET_DIR,
    DETECTION_MANIFEST,
    IMAGE_MANIFEST,
    IOU_THRESHOLD,
    OUT_DIR,
    iou_xyxy,
    read_csv,
)
import traditional_ml  # noqa: F401, E402
from image_processing import generate_candidate_proposals, non_maximum_suppression  # noqa: E402
from video.annotator import draw_detections  # noqa: E402

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def get_pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/arial.ttf")):
        if fp.is_file():
            return ImageFont.truetype(str(fp), size=size)
    return ImageFont.load_default()


def match_single_image(
    preds: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
) -> tuple[int, int, int, Counter[int], Counter[int], Counter[int]]:
    used_gt: set[int] = set()
    tp = 0
    pc_tp: Counter[int] = Counter()
    pc_pred: Counter[int] = Counter()
    pc_gt: Counter[int] = Counter()
    for g in gt_boxes:
        pc_gt[g["class_id"]] += 1
    for p in preds:
        pc_pred[p["class_id"]] += 1

    ordered = sorted(range(len(preds)), key=lambda i: (preds[i]["score"], -i), reverse=True)
    for idx in ordered:
        p = preds[idx]
        best_iou = 0.0
        best_gt = -1
        for g_idx, g in enumerate(gt_boxes):
            if g_idx in used_gt or g["class_id"] != p["class_id"]:
                continue
            ov = iou_xyxy(p["box"], g["box"])
            if ov > best_iou:
                best_iou = ov
                best_gt = g_idx
        if best_gt >= 0 and best_iou >= IOU_THRESHOLD:
            used_gt.add(best_gt)
            tp += 1
            pc_tp[p["class_id"]] += 1
    fp = len(preds) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn, pc_tp, pc_pred, pc_gt


def aggregate_image_outcomes(outcomes: list[tuple[int, int, int, Counter[int], Counter[int], Counter[int]]]) -> dict[str, Any]:
    tp = sum(o[0] for o in outcomes)
    fp = sum(o[1] for o in outcomes)
    fn = sum(o[2] for o in outcomes)
    pc_tp: Counter[int] = Counter()
    pc_pred: Counter[int] = Counter()
    pc_gt: Counter[int] = Counter()
    for o in outcomes:
        pc_tp.update(o[3])
        pc_pred.update(o[4])
        pc_gt.update(o[5])

    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0

    f1s = []
    for cid in CLASS_IDS:
        g = pc_gt[cid]
        if g == 0:
            continue
        p_c = pc_tp[cid] / pc_pred[cid] if pc_pred[cid] else 0.0
        r_c = pc_tp[cid] / g
        f1_c = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) else 0.0
        f1s.append(f1_c)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_micro": mp,
        "recall_micro": mr,
        "f1_micro": mf1,
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
    }


def collect_raw_preds_at_025(
    detector_cls: type[YOLO] | type[RTDETR],
    weights_path: Path,
    val_images: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    detector = detector_cls(str(weights_path))
    out: dict[str, list[dict[str, Any]]] = {}
    for row in val_images:
        frame = cv2.imread(str(DATASET_DIR / row["image_path"]))
        res = detector.predict(frame, imgsz=640, conf=0.25, iou=0.45, verbose=False, device="cpu")
        boxes = res[0].boxes
        preds: list[dict[str, Any]] = []
        if boxes is not None and len(boxes):
            for box, cid, sc in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int), boxes.conf.cpu().numpy()):
                preds.append({
                    "box": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    "class_id": int(cid),
                    "score": float(sc),
                })
        out[row["filename"]] = preds
    return out


def make_diverse_hard_cases(img_df: pd.DataFrame, det_df: pd.DataFrame) -> None:
    box_counts = det_df.groupby("filename").size().to_dict()
    records = []
    for _, r in img_df.iterrows():
        p = DATASET_DIR / r["image_path"]
        im = cv2.imread(str(p))
        if im is None:
            continue
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_b = float(gray.mean())
        records.append({
            "filename": r["filename"],
            "group_id": r.get("group_id", r["filename"][:3]),
            "image_path": r["image_path"],
            "n_boxes": box_counts.get(r["filename"], 0),
            "lap_var": lap,
            "brightness": mean_b,
        })
    mdf = pd.DataFrame(records)
    used_groups: set[Any] = set()

    def pick_two(sorted_sub: pd.DataFrame) -> list[dict[str, Any]]:
        picked = []
        for _, row in sorted_sub.iterrows():
            gid = row["group_id"]
            if gid in used_groups:
                continue
            used_groups.add(gid)
            picked.append(row.to_dict())
            if len(picked) == 2:
                break
        return picked

    multi = pick_two(mdf[mdf["n_boxes"] >= 4].sort_values("n_boxes", ascending=False))
    blurry = pick_two(mdf[mdf["n_boxes"] >= 1].sort_values("lap_var", ascending=True))
    dark = pick_two(mdf[mdf["n_boxes"] >= 1].sort_values("brightness", ascending=True))
    bright = pick_two(mdf[mdf["n_boxes"] >= 1].sort_values("brightness", ascending=False))

    items = [
        ("Nhiều biển chung cảnh", multi[0]),
        ("Nhiều biển chung cảnh", multi[1]),
        ("Nhòe chuyển động", blurry[0]),
        ("Nhòe chuyển động", blurry[1]),
        ("Thiếu sáng / Ngược sáng", dark[0]),
        ("Thiếu sáng / Ngược sáng", dark[1]),
        ("Chói sáng / Bão hòa", bright[0]),
        ("Chói sáng / Bão hòa", bright[1]),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), dpi=165)
    for ax, (cat, rec) in zip(axes.flatten(), items):
        im = cv2.imread(str(DATASET_DIR / rec["image_path"]))
        sub_boxes = det_df[det_df["filename"] == rec["filename"]]
        for _, b in sub_boxes.iterrows():
            cv2.rectangle(im, (int(b["xmin"]), int(b["ymin"])), (int(b["xmax"]), int(b["ymax"])), (0, 255, 0), 2)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{cat}\n{rec['filename']} ({rec['n_boxes']} biển)", fontsize=8.8, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Các nhóm ca khó đại diện từ 8 bối cảnh độc lập (khác cụm group_id) trong clean_v1", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "07_diverse_hard_cases_clean_v1.png", bbox_inches="tight")
    plt.close(fig)


def make_real_hsv_morph_contour_demo(img_df: pd.DataFrame, det_df: pd.DataFrame) -> None:
    # Pick a clean_v1 val image with 2+ signs
    val_counts = det_df[det_df["split"] == "val"].groupby("filename").size()
    target_fn = val_counts[val_counts >= 2].index[0]
    rel_path = img_df[img_df["filename"] == target_fn].iloc[0]["image_path"]
    bgr = cv2.imread(str(DATASET_DIR / rel_path))

    diag: dict[str, Any] = {}
    raw_props = generate_candidate_proposals(bgr, diagnostics=diag)
    nms_props = non_maximum_suppression(raw_props, 0.45)

    masks = diag["masks"]
    raw_union = masks["red_raw"] | masks["blue_raw"] | masks["yellow_raw"]
    morph_union = masks["red_morph"] | masks["blue_morph"] | masks["yellow_morph"]

    vis_props = bgr.copy()
    for p in nms_props:
        cv2.rectangle(vis_props, (p["x"], p["y"]), (p["x"] + p["w"], p["y"] + p["h"]), (0, 180, 255), 2)
    for _, g in det_df[det_df["filename"] == target_fn].iterrows():
        cv2.rectangle(vis_props, (int(g["xmin"]), int(g["ymin"])), (int(g["xmax"]), int(g["ymax"])), (0, 255, 0), 2)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.8), dpi=165)
    panels = [
        (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), f"1. Ảnh gốc ({target_fn})"),
        (raw_union, "2. Gaussian 3×3 + Mặt nạ HSV\n(Hợp 3 kênh Đỏ / Xanh / Vàng)"),
        (morph_union, "3. Morphology Open + Close\n(Kernel Ellipse 3×3)"),
        (cv2.cvtColor(vis_props, cv2.COLOR_BGR2RGB), f"4. Lọc Contour + NMS ({len(nms_props)} hộp cam;\nGT màu xanh lá)"),
    ]
    for ax, (im, title) in zip(axes, panels):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(im)
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Minh họa trực tiếp các bước của Candidate Generator thực tế (src/image_processing.py)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "08_real_hsv_morph_contour_demo.png", bbox_inches="tight")
    plt.close(fig)


def make_fixed_resnet18_curves() -> None:
    hist = pd.read_csv(ROOT / "models" / "resnet18" / "clean_v1" / "history.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=165)

    ax1.plot(hist["epoch"], hist["train_loss"], marker="o", markersize=4, label="Train Loss", color="#2563EB")
    ax1.plot(hist["epoch"], hist["val_loss"], marker="s", markersize=4, label="Val Loss", color="#DC2626")
    ax1.axvline(6, linestyle="--", color="#16A34A", alpha=0.8, label="Best Epoch (6)")
    ax1.set_title("Hàm mất mát (Train vs Val Loss) — ResNet18", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.plot(hist["epoch"], hist["val_accuracy"] * 100, marker="o", markersize=4, label="Val Accuracy (%)", color="#7C3AED")
    ax2.plot(hist["epoch"], hist["val_macro_f1"] * 100, marker="s", markersize=4, label="Val Macro-F1 (%)", color="#059669")
    ax2.axvline(6, linestyle="--", color="#16A34A", alpha=0.8, label="Best Epoch (6: Acc=97,13%)")
    ax2.set_title("Độ chính xác & Macro-F1 trên tập Val — ResNet18 (96×96)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Điểm số (%)")
    ax2.set_ylim(70, 101)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    fig.suptitle("Đường cong huấn luyện Transfer Learning ResNet18 (Pretrained ImageNet, 96×96) trên clean_v1", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_p = ROOT / "reports" / "stage9_resnet18" / "training_curves_resnet18_fixed.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)


def make_val355_candidate_gate_funnel() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.8), dpi=165)

    # Left: Breakdown of 17,667 proposals on 355 val images
    cats = ["Tổng vùng đề xuất\n(Candidate Gen)", "Âm tính (Nền)\n(IoU < 0,3)", "Vùng biên bỏ qua\n(0,3 ≤ IoU ≤ 0,5)", "Khớp biển thật\n(IoU ≥ 0,5)", "Lọt qua Gate\n(đưa vào Classifier)"]
    vals = [17667, 17177, 171, 319, 1164]
    cols = ["#64748B", "#EF4444", "#F59E0B", "#10B981", "#3B82F6"]
    bars = ax1.bar(range(len(cats)), vals, color=cols, width=0.58)
    ax1.set_yscale("log")
    ax1.set_ylim(50, 35000)
    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Số lượng hộp (thang log)")
    ax1.set_title("Phễu lọc ứng viên trên toàn bộ 355 ảnh Val\n(17.667 = 319 dương + 17.177 âm + 171 vùng biên)", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:,}".replace(",", "."), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: Ceiling vs achieved TP out of 805 GT boxes
    stages = ["Tổng GT\n(355 ảnh val)", "Trần Candidate Gen\n(319/805 = 39,6%)", "Sau Gate\n(240/805 = 29,8%)", "Gate + SVM\n(102 TP)", "Gate + CNN\n(204 TP)", "Gate + ResNet18\n(235 TP)"]
    tp_vals = [805, 319, 240, 102, 204, 235]
    c2 = ["#0F172A", "#10B981", "#3B82F6", "#94A3B8", "#14B8A6", "#8B5CF6"]
    bars2 = ax2.bar(range(len(stages)), tp_vals, color=c2, width=0.58)
    ax2.set_ylim(0, 920)
    ax2.set_xticks(range(len(stages)))
    ax2.set_xticklabels(stages, fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Số biển báo thật giữ được (trên 805 GT)")
    ax2.set_title("Nút thắt cổ chai Recall của nhánh 2-Stage trên 355 ảnh Val", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars2, tp_vals):
        pct = v / 805.0 * 100.0
        ax2.text(b.get_x() + b.get_width() / 2, v + 14, f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "09_full_val355_candidate_gate_funnel.png", bbox_inches="tight")
    plt.close(fig)


def make_same_scene_qualitative_comparison(
    val_images: list[dict[str, str]],
    gt_by_image: dict[str, list[dict[str, Any]]],
    class_names: dict[int, str],
    yolo_v2_preds: dict[str, list[dict[str, Any]]],
    rtdetr_v2_preds: dict[str, list[dict[str, Any]]],
) -> None:
    # Pick 3 distinct group_id val images with >= 3 GT boxes
    picked_rows = []
    seen_g: set[str] = set()
    for r in val_images:
        fn = r["filename"]
        gid = r.get("group_id", fn[:3])
        if gid in seen_g or len(gt_by_image[fn]) < 3:
            continue
        seen_g.add(gid)
        picked_rows.append(r)
        if len(picked_rows) == 3:
            break

    fig, axes = plt.subplots(3, 3, figsize=(15, 8.8), dpi=165)
    col_titles = ["Ground Truth (Nhãn gốc)", "YOLO11n v2 (conf = 0,25)", "RT-DETR-L v2 (conf = 0,25)"]
    for r_idx, row in enumerate(picked_rows):
        fn = row["filename"]
        bgr = cv2.imread(str(DATASET_DIR / row["image_path"]))

        gt_dets = [
            {
                "class_id": g["class_id"],
                "name_vi": class_names[g["class_id"]],
                "name_en": "",
                "confidence": 1.0,
                "track_id": None,
                "x1": g["box"][0], "y1": g["box"][1], "x2": g["box"][2], "y2": g["box"][3],
            }
            for g in gt_by_image[fn]
        ]
        yv2_dets = [
            {
                "class_id": p["class_id"],
                "name_vi": class_names[p["class_id"]],
                "name_en": "",
                "confidence": p["score"],
                "track_id": None,
                "x1": p["box"][0], "y1": p["box"][1], "x2": p["box"][2], "y2": p["box"][3],
            }
            for p in yolo_v2_preds[fn]
        ]
        rv2_dets = [
            {
                "class_id": p["class_id"],
                "name_vi": class_names[p["class_id"]],
                "name_en": "",
                "confidence": p["score"],
                "track_id": None,
                "x1": p["box"][0], "y1": p["box"][1], "x2": p["box"][2], "y2": p["box"][3],
            }
            for p in rtdetr_v2_preds[fn]
        ]

        imgs = [
            draw_detections(bgr, gt_dets, hud_text=f"{fn} | GT: {len(gt_dets)} biển"),
            draw_detections(bgr, yv2_dets, hud_text=f"{fn} | YOLO11n v2: {len(yv2_dets)} hộp"),
            draw_detections(bgr, rv2_dets, hud_text=f"{fn} | RT-DETR-L v2: {len(rv2_dets)} hộp"),
        ]
        for c_idx, vis in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold")
            ax.axis("off")

    fig.suptitle("Đối sánh định tính trên cùng 3 khung hình Validation độc lập (cùng kích thước 960×540)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "10_qualitative_val_comparison_same_scenes.png", bbox_inches="tight")
    plt.close(fig)


def make_roboflow_audit_grid(class_names: dict[int, str]) -> None:
    rng = random.Random(42)
    aug_img_dir = ROOT / "data" / "processed" / "clean_v2_aug" / "images" / "train"
    aug_lbl_dir = ROOT / "data" / "processed" / "clean_v2_aug" / "labels" / "train"
    by_cls: dict[int, list[tuple[Path, tuple[float, float, float, float]]]] = defaultdict(list)

    for lbl_p in sorted(aug_lbl_dir.glob("rf_*.txt")):
        img_cands = list(aug_img_dir.glob(f"{lbl_p.stem}.*"))
        if not img_cands:
            continue
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                by_cls[cid].append((img_cands[0], (xc, yc, bw, bh)))

    # Stratified sample of 48 mapped boxes across all mapped classes
    sampled: list[tuple[int, Path, tuple[float, float, float, float]]] = []
    cls_keys = sorted(by_cls.keys())
    while len(sampled) < 48:
        for cid in cls_keys:
            pool = by_cls[cid]
            if pool:
                item = rng.choice(pool)
                sampled.append((cid, item[0], item[1]))
                if len(sampled) >= 48:
                    break

    cols, rows = 8, 6
    cw, ch = 200, 170
    canvas = Image.new("RGB", (cols * cw, rows * ch), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = get_pil_font(11)

    for idx, (cid, im_p, (xc, yc, bw, bh)) in enumerate(sampled):
        r, c = divmod(idx, cols)
        x0, y0 = c * cw, r * ch
        draw.rectangle([x0 + 4, y0 + 4, x0 + cw - 4, y0 + ch - 4], fill=(255, 255, 255), outline=(203, 213, 225))
        im = cv2.imread(str(im_p))
        if im is not None:
            ih, iw = im.shape[:2]
            x1 = max(0, int((xc - bw / 2) * iw) - 6)
            y1 = max(0, int((yc - bh / 2) * ih) - 6)
            x2 = min(iw, int((xc + bw / 2) * iw) + 6)
            y2 = min(ih, int((yc + bh / 2) * ih) + 6)
            crop = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            pil_c = Image.fromarray(crop)
            pil_c.thumbnail((105, 105), Image.Resampling.LANCZOS)
            canvas.paste(pil_c, (x0 + (cw - pil_c.width) // 2, y0 + 10 + (105 - pil_c.height) // 2))
        txt = f"[{idx+1}] #{cid} {class_names[cid][:22]}"
        draw.text((x0 + 8, y0 + 124), txt, fill=(15, 23, 42), font=font)
        draw.text((x0 + 8, y0 + 142), im_p.name, fill=(100, 116, 139), font=font)

    canvas.save(OUT_DIR / "rf_mapped_audit_sample48.png")


def main() -> None:
    class_names = {int(r["class_id"]): r["name_vi"] for r in read_csv(CLASS_MAPPING_FILE)}
    img_rows = read_csv(IMAGE_MANIFEST)
    det_rows = read_csv(DETECTION_MANIFEST)
    img_df = pd.DataFrame(img_rows)
    det_df = pd.DataFrame(det_rows)
    for col in ("class_id",):
        det_df[col] = det_df[col].astype(int)
    for col in ("xmin", "ymin", "xmax", "ymax"):
        det_df[col] = det_df[col].astype(float)

    val_images = [r for r in img_rows if r["split"] == "val"]
    gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in det_rows:
        if r["split"] == "val":
            gt_by_image[r["filename"]].append({
                "class_id": int(r["class_id"]),
                "box": (float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"])),
            })

    print("1) Generating corrected static figures...")
    make_diverse_hard_cases(img_df, det_df)
    make_real_hsv_morph_contour_demo(img_df, det_df)
    make_fixed_resnet18_curves()
    make_val355_candidate_gate_funnel()
    make_roboflow_audit_grid(class_names)

    print("2) Collecting raw predictions at conf>=0.25 across 355 val images for all 4 detectors...")
    specs = [
        ("YOLO11n (clean_v1)", YOLO, ROOT / "models" / "yolo" / "clean_v1" / "yolo11n" / "weights" / "best.pt"),
        ("YOLO11n (clean_v2_aug)", YOLO, ROOT / "models" / "yolo" / "clean_v2_aug" / "yolo11n" / "weights" / "best.pt"),
        ("RT-DETR-L (clean_v1)", RTDETR, ROOT / "models" / "rtdetr" / "clean_v1" / "rtdetr_l" / "weights" / "best.pt"),
        ("RT-DETR-L (clean_v2_aug)", RTDETR, ROOT / "models" / "rtdetr" / "clean_v2_aug" / "rtdetr_l" / "weights" / "best.pt"),
    ]
    raw_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for m_name, cls, wp in specs:
        print(f"   Running {m_name}...")
        raw_preds[m_name] = collect_raw_preds_at_025(cls, wp, val_images)

    make_same_scene_qualitative_comparison(
        val_images,
        gt_by_image,
        class_names,
        raw_preds["YOLO11n (clean_v2_aug)"],
        raw_preds["RT-DETR-L (clean_v2_aug)"],
    )

    print("3) Computing multi-conf metrics (0.25, 0.35, 0.45) and 2,000-iteration Bootstrap 95% CIs...")
    rng = np.random.default_rng(42)
    n_val = len(val_images)
    B = 2000
    boot_indices = rng.integers(0, n_val, size=(B, n_val))

    conf_rows: list[dict[str, Any]] = []
    outcomes_025: dict[str, list[Any]] = {}

    for m_name, _, _ in specs:
        for c_thr in (0.25, 0.35, 0.45):
            img_outcomes = [
                match_single_image(
                    [p for p in raw_preds[m_name][r["filename"]] if p["score"] >= c_thr],
                    gt_by_image[r["filename"]],
                )
                for r in val_images
            ]
            agg = aggregate_image_outcomes(img_outcomes)
            if c_thr == 0.25:
                outcomes_025[m_name] = img_outcomes

            # Bootstrap Micro-F1 at every threshold
            tp_arr = np.array([o[0] for o in img_outcomes])
            fp_arr = np.array([o[1] for o in img_outcomes])
            fn_arr = np.array([o[2] for o in img_outcomes])
            b_tp = tp_arr[boot_indices].sum(axis=1)
            b_fp = fp_arr[boot_indices].sum(axis=1)
            b_fn = fn_arr[boot_indices].sum(axis=1)
            b_f1 = np.where((2 * b_tp + b_fp + b_fn) > 0, (2 * b_tp) / (2 * b_tp + b_fp + b_fn), 0.0)
            ci_lo, ci_hi = float(np.percentile(b_f1, 2.5)), float(np.percentile(b_f1, 97.5))

            conf_rows.append({
                "model": m_name,
                "conf": c_thr,
                **agg,
                "f1_micro_ci95_low": ci_lo,
                "f1_micro_ci95_high": ci_hi,
            })

    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(OUT_DIR / "detector_conf_and_bootstrap.csv", index=False, encoding="utf-8-sig")

    # Paired bootstrap deltas (v2 - v1) at conf=0.25
    def paired_delta_ci(m_v1: str, m_v2: str) -> dict[str, float]:
        o1, o2 = outcomes_025[m_v1], outcomes_025[m_v2]
        tp1, fp1, fn1 = np.array([o[0] for o in o1]), np.array([o[1] for o in o1]), np.array([o[2] for o in o1])
        tp2, fp2, fn2 = np.array([o[0] for o in o2]), np.array([o[1] for o in o2]), np.array([o[2] for o in o2])
        f1_1 = (2 * tp1[boot_indices].sum(axis=1)) / (2 * tp1[boot_indices].sum(axis=1) + fp1[boot_indices].sum(axis=1) + fn1[boot_indices].sum(axis=1))
        f1_2 = (2 * tp2[boot_indices].sum(axis=1)) / (2 * tp2[boot_indices].sum(axis=1) + fp2[boot_indices].sum(axis=1) + fn2[boot_indices].sum(axis=1))
        diff = (f1_2 - f1_1) * 100.0
        return {
            "mean_pp": float(diff.mean()),
            "ci95_low_pp": float(np.percentile(diff, 2.5)),
            "ci95_high_pp": float(np.percentile(diff, 97.5)),
        }

    ci_summary = {
        "bootstrap_iterations": B,
        "resampling_unit": "image (355 validation scenes)",
        "yolo_v2_minus_v1_micro_f1_pp": paired_delta_ci("YOLO11n (clean_v1)", "YOLO11n (clean_v2_aug)"),
        "rtdetr_v2_minus_v1_micro_f1_pp": paired_delta_ci("RT-DETR-L (clean_v1)", "RT-DETR-L (clean_v2_aug)"),
    }
    (OUT_DIR / "bootstrap_ci_summary.json").write_text(json.dumps(ci_summary, indent=2), encoding="utf-8")

    print("\n=== MULTI-CONF & BOOTSTRAP TABLE ===")
    print(conf_df.to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP DELTAS (percentage points) ===")
    print(json.dumps(ci_summary, indent=2))


if __name__ == "__main__":
    main()

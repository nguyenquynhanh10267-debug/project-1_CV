"""Generate a compact, high-legibility two-panel preprocessing figure from clean_v1:
  Left panel (3 rows x 4 cols):
    1) Round sign (~105-130 px original)
    2) Triangle sign with text (~95-130 px original)
    3) Small sign right above is_tiny cutoff (min_side 11-14 px, retained in classification_manifest.csv >= 10 px)
    Columns show: Original crop -> 32x32 (SVM) -> 64x64 (CNN) -> 96x96 (ResNet18)
    rendered at exact 2x integer nearest-neighbor scale (64, 128, 192 px) so BOTH true 1:2:3 pixel size
    and pixelation differences are immediately visible.
  Right panel (3 rows x 2 cols):
    3 edge-near signs from 3 distinct group_ids AND 3 distinct class_ids, comparing
    Zero-padding (black border) vs cv2.BORDER_REPLICATE (no black edge, visible border streak).

Output:
  reports/preprocessing/figures/crop_sizes_and_border_comparison.png
"""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
CLEAN_V1_DIR = ROOT / "data" / "processed" / "clean_v1"
CLS_MANIFEST = CLEAN_V1_DIR / "metadata" / "classification_manifest.csv"
IMG_MANIFEST = CLEAN_V1_DIR / "metadata" / "image_manifest.csv"
OUT_PATH = ROOT / "reports" / "preprocessing" / "figures" / "crop_sizes_and_border_comparison.png"


def get_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [Path("C:/Windows/Fonts/segoeuib.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")]
        if bold
        else [Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/arial.ttf")]
    )
    for p in candidates:
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def crop_square_with_border(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    pad_frac: float = 0.12,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    ih, iw = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    side = int(round(max(bw, bh) * (1.0 + 2.0 * pad_frac)))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    sx1 = int(round(cx - side / 2.0))
    sy1 = int(round(cy - side / 2.0))
    sx2, sy2 = sx1 + side, sy1 + side

    left = max(0, -sx1)
    top = max(0, -sy1)
    right = max(0, sx2 - iw)
    bottom = max(0, sy2 - ih)
    if left or top or right or bottom:
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, border_mode, value=(0, 0, 0))
    else:
        padded = img
    return padded[sy1 + top : sy2 + top, sx1 + left : sx2 + left].copy()


def to_pil_nn(bgr: np.ndarray, disp_side: int) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((disp_side, disp_side), Image.Resampling.NEAREST)


def main() -> None:
    cls_df = pd.read_csv(CLS_MANIFEST)
    img_df = pd.read_csv(IMG_MANIFEST)
    path_map = dict(zip(img_df["filename"], img_df["image_path"]))

    cls_df = cls_df[cls_df["split"] == "train"].copy()
    parsed = [ast.literal_eval(b) for b in cls_df["bbox"]]
    cls_df["xmin"] = [int(round(b[0])) for b in parsed]
    cls_df["ymin"] = [int(round(b[1])) for b in parsed]
    cls_df["xmax"] = [int(round(b[2])) for b in parsed]
    cls_df["ymax"] = [int(round(b[3])) for b in parsed]
    cls_df["bw"] = cls_df["xmax"] - cls_df["xmin"]
    cls_df["bh"] = cls_df["ymax"] - cls_df["ymin"]
    cls_df["min_s"] = cls_df[["bw", "bh"]].min(axis=1)
    cls_df["max_s"] = cls_df[["bw", "bh"]].max(axis=1)
    cls_df["num_id"] = [int("".join(c for c in Path(fn).stem if c.isdigit()) or 0) for fn in cls_df["source_image"]]

    # Left panel: 3 retained classification crops from distinct groups
    # 1) Large detailed round sign (speed limit / height limit / turn prohibition >= 90 px so 32 vs 64 vs 96 is obvious)
    round_row = cls_df[
        (cls_df["class_id"].isin([16, 38, 39, 40, 41, 7, 32])) & (cls_df["min_s"].between(88, 135))
    ].iloc[0]
    used_groups = {round_row["group_id"]}

    # 2) Large detailed triangle sign (Đi chậm #13 or Người đi bộ #0 or Trẻ em #27 >= 85 px)
    tri_row = cls_df[
        (~cls_df["group_id"].isin(used_groups))
        & (cls_df["class_id"].isin([13, 0, 27, 6]))
        & (cls_df["min_s"].between(85, 135))
    ].iloc[0]
    used_groups.add(tri_row["group_id"])

    # 3) Small sign RIGHT ABOVE the is_tiny cutoff (min_side >= 10 px in classification_manifest.csv: pick 11-13 px)
    small_row = cls_df[
        (~cls_df["group_id"].isin(used_groups))
        & (cls_df["min_s"].between(11, 13))
        & (cls_df["max_s"] <= 16)
    ].iloc[0]
    used_groups.add(small_row["group_id"])

    left_samples = [
        (f"1. Biển tròn ({round_row['source_image']})\nBbox gốc: {round_row['bw']}×{round_row['bh']} px", round_row),
        (f"2. Biển tam giác ({tri_row['source_image']})\nBbox gốc: {tri_row['bw']}×{tri_row['bh']} px", tri_row),
        (f"3. Sát ngưỡng lọc ({small_row['source_image']})\nBbox gốc: {small_row['bw']}×{small_row['bh']} px\n(vẫn giữ lại do cạnh ≥ 10 px)", small_row),
    ]

    # Right panel: 3 edge-near bboxes from 3 DIFFERENT group_ids, 3 DIFFERENT class_ids, and >=150 frame separation
    cls_df["edge_dist"] = np.minimum.reduce([
        cls_df["xmin"],
        cls_df["ymin"],
        cls_df["orig_w"] - cls_df["xmax"],
        cls_df["orig_h"] - cls_df["ymax"],
    ])
    edge_samples = []
    used_edge_classes: set[int] = set()
    used_edge_nums: list[int] = []
    for _, r in cls_df[cls_df["min_s"] >= 32].sort_values("edge_dist").iterrows():
        if r["group_id"] in used_groups or int(r["class_id"]) in used_edge_classes:
            continue
        if any(abs(int(r["num_id"]) - n) < 150 for n in used_edge_nums):
            continue
        im_p = CLEAN_V1_DIR / path_map[r["source_image"]]
        im = cv2.imread(str(im_p))
        if im is None:
            continue
        # Ensure padded window crosses image boundary visibly
        side = int(round(max(r["bw"], r["bh"]) * 1.44))
        cx, cy = (r["xmin"] + r["xmax"]) / 2.0, (r["ymin"] + r["ymax"]) / 2.0
        if (cx - side / 2 < -5) or (cy - side / 2 < -5) or (cx + side / 2 > r["orig_w"] + 5) or (cy + side / 2 > r["orig_h"] + 5):
            edge_samples.append((im, r))
            used_groups.add(r["group_id"])
            used_edge_classes.add(int(r["class_id"]))
            used_edge_nums.append(int(r["num_id"]))
        if len(edge_samples) == 3:
            break

    # Build tight Pillow canvas (1500 x 790)
    W, H = 1500, 790
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = get_font(20, bold=True)
    f_sec = get_font(17, bold=True)
    f_col = get_font(15, bold=True)
    f_lbl = get_font(14, bold=False)
    f_lbl_b = get_font(14, bold=True)

    # Panel backgrounds
    draw.rounded_rectangle([12, 12, 955, H - 12], radius=10, fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    draw.rounded_rectangle([970, 12, W - 12, H - 12], radius=10, fill=(248, 250, 252), outline=(203, 213, 225), width=2)

    draw.text((28, 22), "A. Kích thước Crop đúng tỷ lệ pixel (phóng đại 2× Nearest-Neighbor)", fill=(15, 23, 42), font=f_sec)
    draw.text((986, 22), "B. Xử lý biên trên 3 biển sát mép ảnh khác nhau", fill=(15, 23, 42), font=f_sec)

    # Column centers for Left Panel
    # Row label: x=26..250 | Col1 Gốc (150px): center 340 | Col2 32x32 (64px): center 475 | Col3 64x64 (128px): center 605 | Col4 96x96 (192px): center 805
    col_specs = [
        (335, "Crop vuông gốc\n(khung 150 px)", (51, 65, 85)),
        (465, "32×32\n(SVM — 2×)", (30, 64, 175)),
        (600, "64×64\n(CNN — 2×)", (30, 64, 175)),
        (805, "96×96\n(ResNet18 — 2×)", (30, 64, 175)),
    ]
    for cx, ctext, ccol in col_specs:
        draw.multiline_text((cx, 56), ctext, fill=ccol, font=f_col, anchor="ma", align="center", spacing=3)

    row_centers_y = [215, 435, 655]
    for r_idx, (desc, row) in enumerate(left_samples):
        cy = row_centers_y[r_idx]
        if r_idx > 0:
            draw.line([(24, cy - 112), (942, cy - 112)], fill=(226, 232, 240), width=1)
        draw.multiline_text((26, cy - 22), desc, fill=(15, 23, 42), font=f_lbl_b, spacing=5)

        im = cv2.imread(str(CLEAN_V1_DIR / path_map[row["source_image"]]))
        box = (int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"]))
        sq = crop_square_with_border(im, box, pad_frac=0.12, border_mode=cv2.BORDER_REPLICATE)
        c32 = cv2.resize(sq, (32, 32), interpolation=cv2.INTER_AREA)
        c64 = cv2.resize(sq, (64, 64), interpolation=cv2.INTER_AREA)
        c96 = cv2.resize(sq, (96, 96), interpolation=cv2.INTER_AREA)

        renders = [
            (335, to_pil_nn(sq, 150), f"{sq.shape[1]}×{sq.shape[0]} px"),
            (465, to_pil_nn(c32, 64), "32×32 px"),
            (600, to_pil_nn(c64, 128), "64×64 px"),
            (805, to_pil_nn(c96, 192), "96×96 px"),
        ]
        for cx, pim, sub_lbl in renders:
            w_p, h_p = pim.size
            x0, y0 = cx - w_p // 2, cy - h_p // 2 - 6
            canvas.paste(pim, (x0, y0))
            draw.rectangle([x0 - 1, y0 - 1, x0 + w_p, y0 + h_p], outline=(100, 116, 139), width=1)
            draw.text((cx, y0 + h_p + 5), sub_lbl, fill=(71, 85, 105), font=f_lbl, anchor="mt")

    # Right panel headers & 3 distinct edge rows
    draw.multiline_text((1105, 56), "Zero-padding\n(cạnh đen gắt)", fill=(185, 28, 28), font=f_col, anchor="ma", align="center", spacing=3)
    draw.multiline_text((1355, 56), "BORDER_REPLICATE\n(không viền đen; có vệt lặp)", fill=(21, 128, 61), font=f_col, anchor="ma", align="center", spacing=3)

    for r_idx, (im, row) in enumerate(edge_samples):
        cy = row_centers_y[r_idx]
        if r_idx > 0:
            draw.line([(982, cy - 112), (W - 24, cy - 112)], fill=(226, 232, 240), width=1)
        box = (int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"]))
        z_bgr = crop_square_with_border(im, box, pad_frac=0.22, border_mode=cv2.BORDER_CONSTANT)
        r_bgr = crop_square_with_border(im, box, pad_frac=0.22, border_mode=cv2.BORDER_REPLICATE)

        for cx, bgr_crop, col_rgb in [
            (1105, z_bgr, (220, 38, 38)),
            (1355, r_bgr, (22, 163, 74)),
        ]:
            pim = to_pil_nn(bgr_crop, 168)
            x0, y0 = cx - 84, cy - 92
            canvas.paste(pim, (x0, y0))
            draw.rectangle([x0 - 2, y0 - 2, x0 + 169, y0 + 169], outline=col_rgb, width=3)

        tag = f"Mẫu #{r_idx+1}: {row['source_image']} (lớp #{int(row['class_id'])}, {row['group_id']})"
        draw.text((1230, cy + 84), tag, fill=(30, 41, 59), font=f_lbl_b, anchor="mt")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH)
    print("Saved redesigned figure to", OUT_PATH)
    print("Left samples:", [(r["source_image"], int(r["class_id"]), r["bw"], r["bh"]) for _, r in left_samples])
    print("Right edge samples:", [(r["source_image"], int(r["class_id"]), r["group_id"]) for _, r in edge_samples])


if __name__ == "__main__":
    main()

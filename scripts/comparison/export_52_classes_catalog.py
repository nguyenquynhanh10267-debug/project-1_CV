"""Export a single high-resolution catalog image showing representative crops of all 52 predicted traffic sign classes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "data" / "processed" / "clean_v2_aug" / "data.yaml"
TRAIN_IMAGES = ROOT / "data" / "processed" / "clean_v2_aug" / "images" / "train"
TRAIN_LABELS = ROOT / "data" / "processed" / "clean_v2_aug" / "labels" / "train"
OUT_PATH = ROOT / "reports" / "comparison" / "all_52_classes_catalog.png"


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
    ):
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def main() -> None:
    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names: dict[int, str] = {int(k): str(v) for k, v in cfg["names"].items()}

    # Pick the largest crisp crop per class from clean_v2_aug train
    best_crop: dict[int, tuple[float, np.ndarray]] = {}
    for lbl_path in sorted(TRAIN_LABELS.glob("*.txt")):
        if "_aug_" in lbl_path.stem:
            continue
        lines = lbl_path.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        img_candidates = list(TRAIN_IMAGES.glob(f"{lbl_path.stem}.*"))
        if not img_candidates:
            continue
        img = None
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            area = bw * bh
            if cid in best_crop and best_crop[cid][0] >= area:
                continue
            if img is None:
                img = cv2.imread(str(img_candidates[0]))
                if img is None:
                    break
            ih, iw = img.shape[:2]
            x1 = max(0, int((xc - bw / 2.0) * iw) - 4)
            y1 = max(0, int((yc - bh / 2.0) * ih) - 4)
            x2 = min(iw, int((xc + bw / 2.0) * iw) + 4)
            y2 = min(ih, int((yc + bh / 2.0) * ih) + 4)
            if x2 > x1 and y2 > y1:
                best_crop[cid] = (area, img[y1:y2, x1:x2].copy())
        if len(best_crop) == len(names) and all(a > 0.01 for a, _ in best_crop.values()):
            break

    cols = 8
    rows = (len(names) + cols - 1) // cols
    cell_w, cell_h = 220, 185
    header_h = 65
    canvas = Image.new("RGB", (cols * cell_w, header_h + rows * cell_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(24)
    label_font = get_font(12)

    draw.text(
        (20, 18),
        "Danh mục 52 Lớp Biển báo Giao thông Việt Nam (clean_v1 / clean_v2_aug)",
        fill=(15, 23, 42),
        font=title_font,
    )

    for idx, cid in enumerate(sorted(names)):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w
        y0 = header_h + r * cell_h
        draw.rectangle([x0 + 6, y0 + 6, x0 + cell_w - 6, y0 + cell_h - 6], fill=(255, 255, 255), outline=(203, 213, 225), width=1)

        if cid in best_crop:
            crop_rgb = cv2.cvtColor(best_crop[cid][1], cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb)
            pil_crop.thumbnail((110, 110), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - pil_crop.width) // 2
            py = y0 + 14 + (110 - pil_crop.height) // 2
            canvas.paste(pil_crop, (px, py))

        label = f"#{cid} {names[cid]}"
        if len(label) > 28:
            label = label[:27] + "…"
        draw.text((x0 + 12, y0 + 136), label, fill=(30, 41, 59), font=label_font)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH)
    print(f"Saved 52-class catalog ({len(best_crop)}/{len(names)} crops) to {OUT_PATH}")


if __name__ == "__main__":
    main()

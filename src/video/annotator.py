"""Vietnamese-capable bounding box and HUD rendering for traffic sign frames."""

from __future__ import annotations

import colorsys
import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASS_MAPPING = PROJECT_ROOT / "data" / "processed" / "clean_v1" / "metadata" / "class_mapping.csv"

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def load_class_names(mapping_path: Path = DEFAULT_CLASS_MAPPING) -> dict[int, dict[str, str]]:
    """Load official Vietnamese & English names for all 52 traffic sign classes."""
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy class_mapping.csv: {mapping_path}")
    classes: dict[int, dict[str, str]] = {}
    with mapping_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            cid = int(row["class_id"])
            classes[cid] = {
                "name_vi": row["name_vi"],
                "name_en": row["name_en"],
            }
    return classes


def _class_color_rgb(class_id: int) -> tuple[int, int, int]:
    """Deterministic, high-contrast RGB color per class_id."""
    hue = (class_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


@lru_cache(maxsize=8)
def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_detections(
    bgr_frame: np.ndarray,
    detections: list[dict[str, Any]],
    *,
    hud_text: str | None = None,
) -> np.ndarray:
    """Render bounding boxes and Vietnamese Unicode labels onto a BGR frame."""
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("Khung hình đầu vào rỗng.")

    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    h, w = bgr_frame.shape[:2]
    font_size = max(13, min(22, int(round(min(h, w) * 0.028))))
    font = _get_font(font_size)
    box_width = max(2, int(round(min(h, w) / 260)))

    for det in detections:
        x1, y1, x2, y2 = (
            int(round(det["x1"])),
            int(round(det["y1"])),
            int(round(det["x2"])),
            int(round(det["y2"])),
        )
        cid = int(det["class_id"])
        conf = float(det["confidence"])
        label_name = str(det.get("name_vi") or f"Class {cid}")
        track_id = det.get("track_id")
        prefix = f"#{track_id} " if track_id is not None else ""
        text = f"{prefix}{label_name} ({conf:.2f})"

        color = _class_color_rgb(cid)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=box_width)

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 6, 4
        ty1 = max(0, y1 - th - pad_y * 2)
        ty2 = ty1 + th + pad_y * 2
        tx1 = max(0, min(x1, w - tw - pad_x * 2))
        tx2 = min(w, tx1 + tw + pad_x * 2)

        draw.rectangle([tx1, ty1, tx2, ty2], fill=color)
        brightness = (color[0] * 299 + color[1] * 587 + color[2] * 114) / 1000
        text_color = (15, 23, 42) if brightness > 155 else (255, 255, 255)
        draw.text((tx1 + pad_x, ty1 + pad_y - bbox[1]), text, fill=text_color, font=font)

    if hud_text:
        hud_font = _get_font(max(14, font_size))
        hb = draw.textbbox((0, 0), hud_text, font=hud_font)
        hw = hb[2] - hb[0]
        hh = hb[3] - hb[1]
        draw.rectangle([10, 10, 24 + hw, 22 + hh], fill=(15, 23, 42))
        draw.text((17, 15 - hb[1]), hud_text, fill=(248, 250, 252), font=hud_font)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

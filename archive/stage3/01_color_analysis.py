"""Đo đặc trưng màu trên crop train và đề xuất ngưỡng HSV."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from tqdm.auto import tqdm

from config import (
    BRIGHT_BINS, BRIGHTNESS_ADAPTATION, DEFAULT_HSV_THRESHOLDS, FIGURES_DIR, OUTPUT_DIR,
    RAW_IMAGES_DIR, SEED, load_inputs, parse_args,
    seed_everything, select_train_val, setup_logging,
)
from cv_ops import color_mask, to_hsv

LOGGER = setup_logging("01_color_analysis")
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _family(code: str) -> str:
    return code.split(".", 1)[0].split("*", 1)[0].strip() or "?"


def _pixel_colors(hsv: np.ndarray) -> dict[str, np.ndarray]:
    h, s, v = cv2.split(hsv)
    valid = (s >= 45) & (v >= 35)
    return {
        "red": valid & ((h <= 10) | (h >= 160)),
        "blue": valid & (h >= 95) & (h <= 135),
        "yellow": valid & (h >= 13) & (h <= 38),
        "white": (s < 55) & (v > 170),
        "black": v < 50,
    }


def _derive_thresholds(hsv_samples: list[np.ndarray]) -> dict:
    thresholds = json.loads(json.dumps(DEFAULT_HSV_THRESHOLDS))
    for color in ("red", "blue", "yellow"):
        hues, saturations, values = [], [], []
        for hsv in hsv_samples:
            h, s, v = cv2.split(hsv)
            valid = (s >= 45) & (v >= 35)
            if color == "red":
                selected = valid & ((h <= 20) | (h >= 155))
            elif color == "blue":
                selected = valid & (h >= 90) & (h <= 140)
            else:
                selected = valid & (h >= 10) & (h <= 42)
            if np.any(selected):
                hues.append(h[selected].astype(np.float32))
                saturations.append(s[selected].astype(np.float32))
                values.append(v[selected].astype(np.float32))
        if not hues:
            continue
        h_values = np.concatenate(hues)
        s_values = np.concatenate(saturations)
        v_values = np.concatenate(values)
        if color == "red":
            low_h = h_values[h_values <= 20]
            high_h = h_values[h_values >= 155]
            ranges = []
            if len(low_h):
                ranges.append([int(np.clip(np.percentile(low_h, 5), 0, 10)),
                               int(np.clip(np.percentile(low_h, 95), 5, 20))])
            if len(high_h):
                ranges.append([int(np.clip(np.percentile(high_h, 5), 155, 175)),
                               int(np.clip(np.percentile(high_h, 95), 165, 180))])
            thresholds[color]["h_ranges"] = ranges or thresholds[color]["h_ranges"]
        else:
            lower, upper = np.percentile(h_values, [5, 95])
            thresholds[color]["h_ranges"] = [[
                int(np.clip(np.floor(lower), 0, 179)),
                int(np.clip(np.ceil(upper), 0, 179)),
            ]]
        thresholds[color]["s_min"] = int(np.clip(np.percentile(s_values, 5), 35, 120))
        thresholds[color]["v_min"] = int(np.clip(np.percentile(v_values, 5), 25, 100))
        thresholds[color]["sampled_pixels"] = int(len(h_values))
    return thresholds


def main() -> None:
    args = parse_args(__doc__ or "Phân tích HSV.")
    seed_everything()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    split_manifest, annotations, crop_manifest, metadata, mapping, codes = load_inputs()
    selected = select_train_val(split_manifest, args.max_images)
    selected_train = set(selected.loc[selected["split"] == "train", "filename"])
    crops = crop_manifest[
        (crop_manifest["split"] == "train")
        & crop_manifest["source_image"].isin(selected_train)
        & (crop_manifest["crop_path"].map(lambda p: "/train/" in str(p).replace("\\", "/")))
        & (crop_manifest["crop_path"].map(
            lambda p: Path(str(p).replace("\\", "/")).parents[2].name == "64"
        ))
    ].copy()
    bright_by_name = metadata.set_index("filename")["mean_brightness"].to_dict()
    stats_rows, hsv_samples, family_pixels = [], [], {}
    brightness_hsv_samples = {"tối": [], "bình thường": [], "sáng": []}
    class_pixel_counts: dict[int, list[dict[str, float]]] = {}
    failure_rows = []
    annotation_lookup = {
        filename: frame
        for filename, frame in annotations[annotations["filename"].isin(selected_train)].groupby("filename")
    }
    for row in tqdm(crops.itertuples(index=False), total=len(crops), desc="Đo màu crop train"):
        try:
            image = cv2.imread(str(row.crop_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Không đọc được crop")
            hsv = to_hsv(image)
            if len(hsv_samples) < 120:
                hsv_samples.append(hsv)
            masks = _pixel_colors(hsv)
            coverage = {name: float(mask.mean()) for name, mask in masks.items()}
            class_id = int(row.class_id)
            class_pixel_counts.setdefault(class_id, []).append(coverage)
            code = codes[class_id] if class_id < len(codes) else "?"
            family = _family(code)
            if family not in family_pixels:
                family_pixels[family] = []
            # Giới hạn số pixel để biểu đồ không chiếm quá nhiều bộ nhớ.
            if len(family_pixels[family]) < 24:
                flat_hsv = hsv.reshape(-1, 3)
                step = max(1, len(flat_hsv) // 1500)
                family_pixels[family].append(flat_hsv[::step][:1500])
            brightness = bright_by_name.get(row.source_image, np.nan)
            bright_group = pd.cut(
                [brightness], BRIGHT_BINS, labels=["tối", "bình thường", "sáng"],
                include_lowest=True,
            )[0] if pd.notna(brightness) else "không rõ"
            bbox_values = json.loads(row.bbox)
            bbox_side = min(
                float(bbox_values[2]) - float(bbox_values[0]),
                float(bbox_values[3]) - float(bbox_values[1]),
            )
            size_group = "<16" if bbox_side < 16 else ("16-32" if bbox_side < 32 else ("32-64" if bbox_side < 64 else ">64"))
            if str(bright_group) in brightness_hsv_samples and len(brightness_hsv_samples[str(bright_group)]) < 30:
                flat_hsv = hsv.reshape(-1, 3)
                step = max(1, len(flat_hsv) // 1200)
                brightness_hsv_samples[str(bright_group)].append(flat_hsv[::step][:1200])
            source_image = cv2.imread(str(RAW_IMAGES_DIR / Path(row.source_image).name), cv2.IMREAD_COLOR)
            bbox_coverage, context_coverage, contrast = np.nan, np.nan, np.nan
            expected_color = {"P": "red", "W": "yellow", "R": "blue", "I": "blue", "S": "blue"}.get(family)
            gt_rows = annotation_lookup.get(row.source_image)
            if source_image is not None and gt_rows is not None and not gt_rows.empty:
                gt_row = gt_rows.iloc[0]
                # Cùng ảnh có nhiều biển: khớp bbox của manifest theo đúng class và tọa độ.
                try:
                    box = bbox_values
                    box_match = gt_rows[
                        (gt_rows["class_id"].astype(int) == class_id)
                        & (np.abs(gt_rows["xmin"] - box[0]) < 1)
                        & (np.abs(gt_rows["ymin"] - box[1]) < 1)
                    ]
                    if not box_match.empty:
                        gt_row = box_match.iloc[0]
                    x1, y1, x2, y2 = [int(round(value)) for value in (gt_row.xmin, gt_row.ymin, gt_row.xmax, gt_row.ymax)]
                    h0, w0 = source_image.shape[:2]
                    x1, x2 = max(0, x1), min(w0, x2)
                    y1, y2 = max(0, y1), min(h0, y2)
                    if x2 > x1 and y2 > y1:
                        raw_masks = color_mask(source_image, DEFAULT_HSV_THRESHOLDS)
                        if not expected_color:
                            expected_color = max(raw_masks, key=lambda key: raw_masks[key][y1:y2, x1:x2].mean())
                        inner = raw_masks[expected_color][y1:y2, x1:x2]
                        bbox_coverage = float(inner.mean() / 255.0)
                        pad_x, pad_y = max(1, int((x2 - x1) * 0.2)), max(1, int((y2 - y1) * 0.2))
                        ox1, ox2 = max(0, x1 - pad_x), min(w0, x2 + pad_x)
                        oy1, oy2 = max(0, y1 - pad_y), min(h0, y2 + pad_y)
                        outer = raw_masks[expected_color][oy1:oy2, ox1:ox2].copy()
                        outer[y1 - oy1:y2 - oy1, x1 - ox1:x2 - ox1] = 0
                        ring_area = outer.size - inner.size
                        context_coverage = (
                            float(np.count_nonzero(outer) / max(ring_area, 1))
                            if outer.size else 0.0
                        )
                        contrast = bbox_coverage / max(context_coverage, 1e-4)
                except Exception as exc:
                    LOGGER.debug("Không tính được color coverage %s: %s", row.source_image, exc)
            stats_rows.append({
                "class_id": class_id, "class_code": code, "family": family,
                "source_image": row.source_image, "group_id": row.group_id,
                "brightness": brightness, "brightness_group": str(bright_group),
                "bbox_side_px": bbox_side, "size_group": size_group,
                "bbox_color": expected_color or "unknown",
                "bbox_color_coverage": bbox_coverage,
                "context_color_coverage": context_coverage,
                "color_contrast": contrast,
                **{f"{key}_coverage": value for key, value in coverage.items()},
            })
        except Exception as exc:
            failure_rows.append({"crop_path": row.crop_path, "error": str(exc)})
            LOGGER.warning("Bỏ qua crop lỗi %s: %s", row.crop_path, exc)

    color_stats = pd.DataFrame(stats_rows)
    if color_stats.empty:
        raise RuntimeError("Không có crop train hợp lệ để phân tích màu.")
    color_stats.to_csv(OUTPUT_DIR / "color_stats.csv", index=False, encoding="utf-8-sig")
    coverage_summary = color_stats.groupby(
        ["family", "brightness_group", "size_group"], dropna=False
    ).agg(
        n_crops=("source_image", "size"),
        bbox_color_coverage=("bbox_color_coverage", "mean"),
        context_color_coverage=("context_color_coverage", "mean"),
        color_contrast=("color_contrast", "mean"),
    ).reset_index()
    coverage_summary.to_csv(
        OUTPUT_DIR / "color_coverage_summary.csv", index=False, encoding="utf-8-sig"
    )
    if failure_rows:
        pd.DataFrame(failure_rows).to_csv(
            OUTPUT_DIR / "color_analysis_errors.csv", index=False, encoding="utf-8-sig"
        )
    else:
        (OUTPUT_DIR / "color_analysis_errors.csv").unlink(missing_ok=True)

    thresholds = _derive_thresholds(hsv_samples)
    threshold_doc = {
        "source_split": "train",
        "source_images": int(len(selected_train)),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": thresholds,
        "notes_vi": "Ngưỡng khởi tạo ước lượng từ phân vị pixel HSV trên crop train; chỉ lựa chọn cấu hình trên val.",
        "adaptive_brightness": BRIGHTNESS_ADAPTATION,
    }
    (OUTPUT_DIR / "thresholds.yaml").write_text(
        yaml.safe_dump(threshold_doc, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    expected_color = {"P": "red", "W": "yellow", "R": "blue", "I": "blue", "S": "blue"}
    class_rows = []
    for class_id, values in class_pixel_counts.items():
        code = codes[class_id] if class_id < len(codes) else "?"
        family = _family(code)
        mean = pd.DataFrame(values).mean()
        expected = expected_color.get(family)
        expected_coverage = mean.get(f"{expected}_coverage", np.nan) if expected else np.nan
        competitors = {
            name: mean.get(f"{name}_coverage", np.nan)
            for name in ("red", "blue", "yellow")
        }
        dominant = max(competitors, key=lambda key: competitors[key])
        class_rows.append({
            "class_id": class_id,
            "class_code": code,
            "family_hypothesis": family,
            "expected_color_hypothesis": expected or "unassigned",
            "dominant_measured_color": dominant,
            **{name: float(value) for name, value in competitors.items()},
            "expected_color_coverage": float(expected_coverage) if pd.notna(expected_coverage) else np.nan,
            "hypothesis_conflict": bool(expected and dominant != expected and competitors[dominant] > 0.05),
        })
    class_stats = pd.DataFrame(class_rows).sort_values("class_id")
    class_stats.to_csv(OUTPUT_DIR / "color_family_hypotheses.csv", index=False, encoding="utf-8-sig")

    # Histogram HSV và heatmap H-S được tách theo tiền tố mã lớp.
    families = sorted(family_pixels)
    fig, axes = plt.subplots(len(families), 4, figsize=(20, max(4, 3 * len(families))))
    if len(families) == 1:
        axes = np.array([axes])
    for idx, family in enumerate(families):
        samples = np.concatenate(family_pixels[family], axis=0)
        for channel, name, bins, maximum in (
            (0, "H", 36, 180), (1, "S", 32, 256), (2, "V", 32, 256)
        ):
            axes[idx, channel].hist(
                samples[:, channel], bins=bins, range=(0, maximum),
                color="#607d8b", alpha=0.8,
            )
            axes[idx, channel].set(
                title=f"Kênh {name} họ {family}",
                xlabel=f"{name} (OpenCV)", ylabel="Số pixel",
            )
        hist, xedges, yedges = np.histogram2d(samples[:, 0], samples[:, 1], bins=(36, 32), range=((0, 180), (0, 256)))
        sns.heatmap(hist.T, ax=axes[idx, 3], cmap="mako", cbar=False)
        axes[idx, 3].set(title=f"Heatmap H-S họ {family}", xlabel="Bin Hue", ylabel="Bin Saturation")
    fig.suptitle("Phân bố màu HSV theo họ mã lớp (giả thuyết cần kiểm chứng)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hsv_by_family.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    all_pixels = np.concatenate([image.reshape(-1, 3)[::max(1, image.size // 9000)] for image in hsv_samples], axis=0)
    for index, (axis, name, maximum) in enumerate(zip(axes, ("H", "S", "V"), (180, 256, 256))):
        axis.hist(all_pixels[:, index], bins=36, range=(0, maximum), color="#336699")
        if name == "H":
            for params in thresholds.values():
                for low, high in params["h_ranges"]:
                    axis.axvspan(low, high, alpha=0.08)
        elif name == "S":
            axis.axvline(min(value["s_min"] for value in thresholds.values()), color="red", linestyle="--")
        else:
            axis.axvline(min(value["v_min"] for value in thresholds.values()), color="red", linestyle="--")
        axis.set(title=f"Phân bố kênh {name}", xlabel=name, ylabel="Số pixel")
    fig.suptitle("Phân bố HSV trên crop train")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hsv_histograms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    brightness_rows = []
    for row in stats_rows:
        brightness_rows.append(row)
    brightness_frame = pd.DataFrame(brightness_rows)
    fig, axis = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=brightness_frame, x="brightness_group", y="red_coverage", ax=axis)
    axis.set(title="Độ phủ màu đỏ theo nhóm độ sáng", xlabel="Nhóm độ sáng", ylabel="Tỷ lệ pixel đỏ")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "color_by_brightness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    for row_index, group in enumerate(("tối", "bình thường", "sáng")):
        group_samples = brightness_hsv_samples[group]
        if not group_samples:
            for axis in axes[row_index]:
                axis.axis("off")
            continue
        pixels = np.concatenate(group_samples, axis=0)
        for column, (channel, name, maximum) in enumerate(((0, "H", 180), (1, "S", 256), (2, "V", 256))):
            axes[row_index, column].hist(pixels[:, channel], bins=36, range=(0, maximum), color="#336699")
            axes[row_index, column].set(
                title=f"{group} — kênh {name}", xlabel=f"{name} (OpenCV)", ylabel="Số pixel"
            )
    fig.suptitle("Phân bố HSV theo độ sáng cảnh")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hsv_by_brightness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    conflicts = class_stats[class_stats["hypothesis_conflict"]]
    pd.DataFrame([{
        "train_images": len(selected_train),
        "train_crops": len(color_stats),
        "color_thresholds": json.dumps(thresholds, ensure_ascii=False),
        "conflicting_classes": ", ".join(
            f'{int(row.class_id)}:{row.class_code}' for row in conflicts.itertuples(index=False)
        ),
    }]).to_csv(OUTPUT_DIR / "color_summary.csv", index=False, encoding="utf-8-sig")
    LOGGER.info(
        "Phân tích màu hoàn tất: %d ảnh train, %d crop, %d lớp mâu thuẫn giả thuyết màu.",
        len(selected_train), len(color_stats), len(conflicts),
    )


if __name__ == "__main__":
    main()

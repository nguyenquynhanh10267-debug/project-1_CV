"""Đánh giá descriptor contour trên crop biển báo tập train."""

from __future__ import annotations

import cv2
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm.auto import tqdm

from config import FIGURES_DIR, OUTPUT_DIR, load_inputs, parse_args, select_train_val, setup_logging
from cv_ops import color_mask, shape_descriptor

LOGGER = setup_logging("03_shape_analysis")
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
FAMILY_EXPECTED = {"W": "triangle", "P": "circle", "R": "circle", "I": "rectangle", "S": "rectangle"}
FAMILY_COLOR = {"W": "yellow", "P": "red", "R": "blue", "I": "blue", "S": "blue"}


def _size_group(side: float) -> str:
    if side < 16:
        return "<16"
    if side < 32:
        return "16-32"
    if side < 64:
        return "32-64"
    return ">64"


def main() -> None:
    args = parse_args(__doc__ or "Phân tích hình dạng.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    split, _, crop_manifest, metadata, mapping, codes = load_inputs()
    selected = select_train_val(split, args.max_images)
    train_images = set(selected.loc[selected["split"] == "train", "filename"])
    crops = crop_manifest[
        (crop_manifest["split"] == "train")
        & crop_manifest["source_image"].isin(train_images)
        & (crop_manifest["crop_path"].map(lambda p: "/train/" in str(p).replace("\\", "/")))
        & (crop_manifest["crop_path"].map(
            lambda p: Path(str(p).replace("\\", "/")).parents[2].name == "64"
        ))
    ].copy()
    brightness = metadata.set_index("filename")["mean_brightness"].to_dict()
    expected_labels, predicted_labels, records, failures = [], [], [], []
    image_samples = []
    mapping_names = mapping.set_index("class_id")["name_vi"].to_dict()
    for row in tqdm(crops.itertuples(index=False), total=len(crops), desc="Đánh giá contour"):
        try:
            image = cv2.imread(str(row.crop_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Không đọc được crop")
            class_id = int(row.class_id)
            code = codes[class_id] if class_id < len(codes) else "?"
            family = code.split(".", 1)[0].split("*", 1)[0]
            expected = FAMILY_EXPECTED.get(family, "unassigned")
            color = FAMILY_COLOR.get(family)
            if color:
                seed = {
                    color: {
                        "red": {"h_ranges": [[0, 10], [160, 180]], "s_min": 50, "v_min": 35},
                        "blue": {"h_ranges": [[90, 140]], "s_min": 45, "v_min": 30},
                        "yellow": {"h_ranges": [[10, 42]], "s_min": 45, "v_min": 30},
                    }[color]
                }
                mask = color_mask(image, seed)[color]
            else:
                seed = {
                    "red": {"h_ranges": [[0, 10], [160, 180]], "s_min": 50, "v_min": 35},
                    "blue": {"h_ranges": [[90, 140]], "s_min": 45, "v_min": 30},
                    "yellow": {"h_ranges": [[10, 42]], "s_min": 45, "v_min": 30},
                }
                masks = color_mask(image, seed)
                mask = np.maximum.reduce(list(masks.values()))
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                descriptor = shape_descriptor(max(contours, key=cv2.contourArea))
                predicted = descriptor["shape"]
            else:
                descriptor = {
                    "area": 0.0, "perimeter": 0.0, "circularity": 0.0,
                    "vertices": 0, "extent": 0.0, "solidity": 0.0,
                    "aspect_ratio": 1.0,
                }
                predicted = "no_contour"
            hough = cv2.HoughCircles(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.HOUGH_GRADIENT,
                dp=1.2, minDist=12, param1=80, param2=24, minRadius=5, maxRadius=30,
            )
            image_brightness = brightness.get(row.source_image, np.nan)
            brightness_group = "tối" if image_brightness < 80 else ("sáng" if image_brightness >= 150 else "bình thường")
            bbox = json.loads(row.bbox)
            side = min(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))
            is_correct = predicted == expected if expected != "unassigned" else np.nan
            records.append({
                "source_image": row.source_image,
                "class_id": class_id,
                "class_name": mapping_names.get(class_id, ""),
                "class_code": code,
                "family": family,
                "expected_shape_hypothesis": expected,
                "predicted_shape": predicted,
                "is_correct": is_correct,
                "size_group": _size_group(side),
                "brightness_group": brightness_group,
                "brightness": image_brightness,
                "hough_circle_found": bool(hough is not None),
                **{key: descriptor[key] for key in ("circularity", "vertices", "extent", "solidity", "aspect_ratio")},
                "crop_path": row.crop_path,
            })
            if expected != "unassigned":
                expected_labels.append(expected)
                predicted_labels.append(predicted)
            if expected != "unassigned" and predicted != expected and len(image_samples) < 60:
                image_samples.append((image, f"{row.source_image} | GT:{expected} pred:{predicted}"))
        except Exception as exc:
            failures.append({"crop_path": row.crop_path, "error": str(exc)})
            LOGGER.warning("Crop contour lỗi %s: %s", row.crop_path, exc)

    frame = pd.DataFrame(records)
    frame.to_csv(OUTPUT_DIR / "shape_eval.csv", index=False, encoding="utf-8-sig")
    if failures:
        pd.DataFrame(failures).to_csv(OUTPUT_DIR / "shape_analysis_errors.csv", index=False, encoding="utf-8-sig")
    else:
        (OUTPUT_DIR / "shape_analysis_errors.csv").unlink(missing_ok=True)
    evaluated = frame[frame["expected_shape_hypothesis"] != "unassigned"]
    if not evaluated.empty:
        matrix = pd.crosstab(evaluated["expected_shape_hypothesis"], evaluated["predicted_shape"])
        matrix.to_csv(OUTPUT_DIR / "shape_confusion.csv", encoding="utf-8-sig")
        accuracy = float(evaluated["is_correct"].mean())
        LOGGER.info("Độ chính xác luật hình dạng trên %d crop có giả thuyết: %.3f", len(evaluated), accuracy)
        by_group = evaluated.groupby(["size_group", "brightness_group"], dropna=False)["is_correct"].agg(["mean", "count"]).reset_index()
        by_group.to_csv(OUTPUT_DIR / "shape_accuracy_by_condition.csv", index=False, encoding="utf-8-sig")
    if image_samples:
        columns = 6
        rows = (len(image_samples) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(18, 3 * rows))
        axes = np.array(axes).reshape(-1)
        for axis, (image, title) in zip(axes, image_samples):
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axis.set_title(title, fontsize=7)
            axis.axis("off")
        for axis in axes[len(image_samples):]:
            axis.axis("off")
        fig.suptitle("Crop có hình dạng đo được khác giả thuyết — cần rà soát thủ công")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "shape_misclassified_crops.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    LOGGER.info("Phân tích hình dạng hoàn tất với %d crop train; không đọc test.", len(frame))


if __name__ == "__main__":
    main()

"""Xuất ảnh và nhãn YOLO theo split group đã chọn."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from config import (
    CLASS_NAMES_VI_PATH,
    OUT_DIR,
    RAW_DIR,
    SEED,
    ensure_inputs,
    parse_args,
    read_class_names,
    seed_everything,
    setup_logging,
)

LOGGER = setup_logging("03_build_detection")
DETECTION_DIR = OUT_DIR / "detection"
SPLITS = ("train", "val", "test")


def build_yolo_line(row: pd.Series, width: int, height: int) -> str:
    class_id = int(row["class_id"])
    x1 = float(np.clip(row["xmin"], 0, width))
    y1 = float(np.clip(row["ymin"], 0, height))
    x2 = float(np.clip(row["xmax"], 0, width))
    y2 = float(np.clip(row["ymax"], 0, height))
    box_width, box_height = x2 - x1, y2 - y1
    if box_width <= 0 or box_height <= 0:
        raise ValueError(f"BBox rỗng sau khi clip: {row.to_dict()}")
    values = [
        (x1 + x2) / (2 * width),
        (y1 + y2) / (2 * height),
        box_width / width,
        box_height / height,
    ]
    if any(value < 0 or value > 1 for value in values):
        raise ValueError(f"Tọa độ YOLO nằm ngoài [0,1]: {values}")
    return f"{class_id} " + " ".join(f"{value:.8f}" for value in values)


def write_data_yaml(class_names: list[str]) -> None:
    config = {
        "path": str(DETECTION_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": class_names,
    }
    text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    (DETECTION_DIR / "data.yaml").write_text(text, encoding="utf-8")
    (OUT_DIR.parent / "data.yaml").write_text(text, encoding="utf-8")

    hyp = {
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 5.0,
        "translate": 0.1,
        "scale": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.4,
        "mosaic": 1.0,
        "close_mosaic": 10,
    }
    (DETECTION_DIR / "detection_train_hyp.yaml").write_text(
        "# imgsz khuyến nghị: 960; nên thử 1280 vì median bbox xấp xỉ 34 px.\n"
        + yaml.safe_dump(hyp, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def create_visual_check(
    manifest: pd.DataFrame,
    annotations: pd.DataFrame,
    class_names: list[str],
) -> None:
    annotated = manifest[manifest["filename"].isin(annotations["filename"].unique())]
    samples = annotated.sample(n=min(12, len(annotated)), random_state=SEED)
    if samples.empty:
        LOGGER.warning("Không có ảnh bbox để tạo preview detection.")
        return
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    for axis, item in zip(axes.ravel(), samples.itertuples(index=False)):
        image_path = DETECTION_DIR / "images" / item.split / item.filename
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            axis.set_title(f"Không đọc được: {item.filename}")
            axis.axis("off")
            continue
        height, width = image.shape[:2]
        label_path = DETECTION_DIR / "labels" / item.split / f"{Path(item.filename).stem}.txt"
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                values = line.split()
                if len(values) != 5:
                    continue
                class_id, xc, yc, box_w, box_h = int(values[0]), *map(float, values[1:])
                x1 = (xc - box_w / 2) * width
                y1 = (yc - box_h / 2) * height
                rect_w, rect_h = box_w * width, box_h * height
                axis.add_patch(
                    plt.Rectangle((x1, y1), rect_w, rect_h, fill=False, color="red", linewidth=1.5)
                )
                name = class_names[class_id] if class_id < len(class_names) else str(class_id)
                axis.text(
                    x1, y1, name, color="white", fontsize=6,
                    bbox={"facecolor": "red", "alpha": 0.7, "pad": 1},
                )
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axis.set_title(f"{item.filename} — {item.split}", fontsize=8)
        except Exception:
            LOGGER.exception("Không thể đọc label preview: %s", label_path)
            axis.set_title(f"Lỗi label: {item.filename}")
        axis.axis("off")
    for axis in axes.ravel()[len(samples):]:
        axis.axis("off")
    fig.suptitle("Kiểm tra trực quan 12 ảnh detection (đọc lại nhãn đã xuất)")
    plt.tight_layout()
    plt.savefig(DETECTION_DIR / "detection_preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parse_args("Tạo bộ dữ liệu detection định dạng YOLO.")
    seed_everything(SEED)
    ensure_inputs()
    manifest = pd.read_csv(OUT_DIR / "split_manifest.csv", encoding="utf-8-sig")
    annotations = pd.read_csv(OUT_DIR / "annotations_fixed.csv", encoding="utf-8-sig")
    class_names = read_class_names(CLASS_NAMES_VI_PATH)
    if len(class_names) != 52:
        LOGGER.warning("Danh sách lớp có %d tên, khác số lớp mong đợi 52.", len(class_names))

    for split in SPLITS:
        for directory in (
            DETECTION_DIR / "images" / split,
            DETECTION_DIR / "labels" / split,
        ):
            directory.mkdir(parents=True, exist_ok=True)
            for existing in directory.iterdir():
                if existing.is_file():
                    existing.unlink()

    split_by_name = manifest.set_index("filename")["split"].to_dict()
    annotations_by_name = {
        name: group.sort_values(["class_id", "xmin", "ymin"]).reset_index(drop=True)
        for name, group in annotations.groupby("filename")
    }
    failures = []
    written_boxes = 0
    written_image_count = 0
    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="Xuất YOLO"):
        source = RAW_DIR / "images" / row.filename
        image_output = DETECTION_DIR / "images" / row.split / row.filename
        label_output = DETECTION_DIR / "labels" / row.split / f"{Path(row.filename).stem}.txt"
        try:
            if row.split not in SPLITS:
                raise ValueError(f"Split không hợp lệ: {row.split}")
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, image_output)
            image = cv2.imread(str(image_output), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Ảnh sau khi copy không đọc được")
            height, width = image.shape[:2]
            output_lines = []
            for _, bbox in annotations_by_name.get(row.filename, pd.DataFrame()).iterrows():
                class_id = int(bbox["class_id"])
                if not 0 <= class_id < len(class_names):
                    raise ValueError(f"class_id ngoài phạm vi: {class_id}")
                output_lines.append(build_yolo_line(bbox, width, height))
            label_output.write_text(
                "\n".join(output_lines) + ("\n" if output_lines else ""),
                encoding="utf-8",
            )
            written_boxes += len(output_lines)
            written_image_count += 1
        except Exception as exc:
            failures.append({"filename": row.filename, "error": str(exc)})
            LOGGER.exception("Lỗi khi xuất detection cho %s", row.filename)
            if image_output.exists():
                label_output.write_text("", encoding="utf-8")

    expected_boxes = len(annotations)
    if written_boxes != expected_boxes:
        LOGGER.error("Đã ghi %d/%d bbox; xem detection_errors.csv.", written_boxes, expected_boxes)
    if failures:
        pd.DataFrame(failures).to_csv(
            DETECTION_DIR / "detection_errors.csv", index=False, encoding="utf-8-sig"
        )
    else:
        (DETECTION_DIR / "detection_errors.csv").unlink(missing_ok=True)
    assert written_boxes == expected_boxes, (
        f"Tổng bbox detection ({written_boxes}) khác annotations_fixed.csv ({expected_boxes})."
    )
    for row in manifest.itertuples(index=False):
        image_path = DETECTION_DIR / "images" / row.split / row.filename
        if image_path.exists():
            label_path = DETECTION_DIR / "labels" / row.split / f"{Path(row.filename).stem}.txt"
            assert label_path.is_file(), f"Thiếu file label: {label_path}"

    write_data_yaml(class_names)
    create_visual_check(manifest, annotations, class_names)
    total_labels = sum(
        1 for split in SPLITS
        for path in (DETECTION_DIR / "labels" / split).glob("*.txt")
    )
    assert total_labels == written_image_count
    LOGGER.info(
        "Detection hoàn tất: %d ảnh, %d bbox, %d label files.",
        written_image_count, written_boxes, total_labels,
    )


if __name__ == "__main__":
    main()

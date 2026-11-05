"""Augment chỉ tập train sau khi group split đã cố định."""

from __future__ import annotations

import inspect
import logging
import random
import shutil
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm

from config import (
    AUG_MAX_MULT,
    AUG_TARGET_PER_CLASS,
    CROP_SIZES,
    OUT_DIR,
    RARE_CLASS_THRESHOLD,
    SEED,
    parse_args,
    seed_everything,
    setup_logging,
)

LOGGER = setup_logging("05_augment_classification")
AUGMENTED_DIR = OUT_DIR / "classification_aug"


def image_compression_transform():
    parameters = inspect.signature(A.ImageCompression).parameters
    if "quality_range" in parameters:
        return A.ImageCompression(quality_range=(75, 100), p=0.25)
    return A.ImageCompression(quality_lower=75, quality_upper=100, p=0.25)


def build_augmentation():
    """Không dùng flip vì có lớp biển báo mang ý nghĩa trái/phải."""
    affine_parameters = inspect.signature(A.Affine).parameters
    border_argument = (
        {"border_mode": cv2.BORDER_REPLICATE}
        if "border_mode" in affine_parameters
        else {"mode": cv2.BORDER_REPLICATE}
    )
    return A.Compose([
        A.Rotate(limit=10, border_mode=cv2.BORDER_REPLICATE, p=0.65),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.6
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.35),
        A.Affine(
            scale=(0.85, 1.15),
            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            **border_argument,
            p=0.65,
        ),
        A.GaussNoise(p=0.25),
        A.MotionBlur(blur_limit=(3, 5), p=0.2),
        A.Perspective(scale=(0.01, 0.04), keep_size=True, p=0.2),
        image_compression_transform(),
    ])


def remove_previous_outputs(manifest_path):
    if not manifest_path.exists():
        return
    try:
        previous = pd.read_csv(manifest_path, encoding="utf-8-sig")
        for path_text in previous.get("crop_path", pd.Series(dtype=str)).dropna():
            path = Path(path_text)
            if path.exists() and path.is_file() and AUGMENTED_DIR in path.parents:
                path.unlink()
    except Exception:
        LOGGER.exception("Không dọn được output augmentation trước đó.")


def main() -> None:
    parse_args("Tăng cường ảnh chỉ cho tập train.")
    seed_everything(SEED)
    random.seed(SEED)
    source_manifest_path = OUT_DIR / "classification_manifest.csv"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Chưa có manifest classification: {source_manifest_path}")
    source_manifest = pd.read_csv(source_manifest_path, encoding="utf-8-sig")
    transform = build_augmentation()
    all_records = []
    failures = []

    for size in CROP_SIZES:
        output_manifest_path = AUGMENTED_DIR / str(size) / "manifest.csv"
        remove_previous_outputs(output_manifest_path)
        frame = source_manifest[
            source_manifest["crop_path"].map(
                lambda value: Path(value).parents[2].name == str(size)
            )
        ].copy()
        train = frame[frame["split"] == "train"]
        if train.empty:
            LOGGER.warning("Không có crop train cho kích thước %d.", size)
            continue

        per_size_records = []
        original_by_class = {}
        for class_id, class_rows in train.groupby("class_id"):
            class_rows = class_rows.sort_values("crop_path").reset_index(drop=True)
            original_by_class[int(class_id)] = class_rows
            class_folder = AUGMENTED_DIR / str(size) / "train" / f"{int(class_id):02d}"
            class_folder.mkdir(parents=True, exist_ok=True)
            for row in class_rows.itertuples(index=False):
                source_path = Path(row.crop_path)
                try:
                    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("Không đọc được ảnh crop gốc")
                    output_path = class_folder / source_path.name
                    shutil.copy2(source_path, output_path)
                    per_size_records.append({
                        **row._asdict(),
                        "crop_path": str(output_path.resolve()),
                        "is_aug": False,
                        "source_crop": str(source_path.resolve()),
                    })
                except Exception as exc:
                    failures.append({
                        "size": size, "class_id": int(class_id),
                        "crop_path": str(source_path), "error": str(exc),
                    })
                    LOGGER.exception("Không thể sao chép crop gốc %s", source_path)

            count = len(class_rows)
            n_add = min(
                max(AUG_TARGET_PER_CLASS - count, 0),
                count * (AUG_MAX_MULT - 1),
            )
            if n_add == 0:
                continue
            for augmentation_index in tqdm(
                range(n_add),
                desc=f"Augment size={size}, class={int(class_id):02d}",
                leave=False,
            ):
                source_row = class_rows.iloc[augmentation_index % count]
                source_path = Path(source_row["crop_path"])
                try:
                    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("Không đọc được crop gốc")
                    augmented = transform(image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))["image"]
                    augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)
                    filename = (
                        f"{source_path.stem}_aug_{augmentation_index + 1:06d}.png"
                    )
                    output_path = class_folder / filename
                    if not cv2.imwrite(str(output_path), augmented_bgr):
                        raise OSError(f"Không ghi được ảnh augment: {output_path}")
                    record = source_row.to_dict()
                    record.update({
                        "crop_path": str(output_path.resolve()),
                        "split": "train",
                        "is_aug": True,
                        "source_crop": str(source_path.resolve()),
                    })
                    per_size_records.append(record)
                except Exception as exc:
                    failures.append({
                        "size": size, "class_id": int(class_id),
                        "crop_path": str(source_path), "error": str(exc),
                    })
                    LOGGER.exception(
                        "Augmentation lỗi size=%d class=%d source=%s",
                        size, class_id, source_path,
                    )

        size_manifest = pd.DataFrame(per_size_records)
        size_manifest["size"] = size
        size_manifest.to_csv(output_manifest_path, index=False, encoding="utf-8-sig")
        all_records.extend(per_size_records)

    if failures:
        pd.DataFrame(failures).to_csv(
            OUT_DIR / "classification_augmentation_errors.csv",
            index=False, encoding="utf-8-sig",
        )
    else:
        (OUT_DIR / "classification_augmentation_errors.csv").unlink(missing_ok=True)

    train_sizes = source_manifest[source_manifest["split"] == "train"].groupby("class_id").size()
    rare_classes = train_sizes[
        train_sizes < RARE_CLASS_THRESHOLD
    ].sort_values().index.tolist()
    preview_classes = (rare_classes + [class_id for class_id in train_sizes.index if class_id not in rare_classes])[:6]
    plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    preview_size = CROP_SIZES[0]
    source_size = source_manifest[
        source_manifest["crop_path"].map(
            lambda value: Path(value).parents[2].name == str(preview_size)
        )
    ]
    aug_size = pd.DataFrame(all_records)
    if not aug_size.empty:
        aug_size = aug_size[
            aug_size["crop_path"].map(
                lambda value: Path(value).parents[2].name == str(preview_size)
            )
        ]
    fig, axes = plt.subplots(max(len(preview_classes), 1), 4, figsize=(12, max(3, len(preview_classes) * 2.8)))
    if len(preview_classes) == 1:
        axes = axes.reshape(1, -1)
    for row_index, class_id in enumerate(preview_classes):
        source_rows = source_size[
            (source_size["class_id"] == class_id) & (source_size["split"] == "train")
        ]
        augmented_rows = aug_size[
            (aug_size["class_id"] == class_id) & (aug_size["is_aug"] == True)
        ] if not aug_size.empty else pd.DataFrame()
        chosen_source = source_rows.iloc[0] if not source_rows.empty else None
        candidates = [chosen_source]
        if chosen_source is not None and not augmented_rows.empty:
            variants = augmented_rows[
                augmented_rows["source_crop"] == chosen_source["crop_path"]
            ].head(3)
            candidates.extend([row for _, row in variants.iterrows()])
        for column_index, axis in enumerate(axes[row_index]):
            if column_index >= len(candidates) or candidates[column_index] is None:
                axis.axis("off")
                continue
            record = candidates[column_index]
            image = cv2.imread(str(record["crop_path"]), cv2.IMREAD_COLOR)
            if image is not None:
                axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                axis.set_title("Gốc" if column_index == 0 else f"Aug {column_index}", fontsize=8)
            axis.axis("off")
    fig.suptitle("Ảnh gốc và biến thể augmentation — các lớp ít mẫu")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "augmentation_preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    aug_root = AUGMENTED_DIR
    forbidden = [
        path
        for size in CROP_SIZES
        for split in ("val", "test")
        for path in (aug_root / str(size) / split).rglob("*")
        if path.is_file()
    ] if aug_root.exists() else []
    assert not forbidden, f"Phát hiện file augmentation ở val/test: {forbidden[:3]}"
    LOGGER.info(
        "Augmentation hoàn tất: %d ảnh augment; mục tiêu/lớp=%d, giới hạn nhân=%d.",
        sum(bool(record.get("is_aug")) for record in all_records),
        AUG_TARGET_PER_CLASS, AUG_MAX_MULT,
    )


if __name__ == "__main__":
    main()

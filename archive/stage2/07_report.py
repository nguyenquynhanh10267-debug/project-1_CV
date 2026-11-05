"""Tạo class mapping và báo cáo tổng kết Stage 2."""

from __future__ import annotations

import pandas as pd

from config import (
    CLASS_NAMES_EN_PATH,
    CLASS_NAMES_VI_PATH,
    CROP_PAD_RATIO,
    CROP_SIZES,
    MIN_CROP_PX,
    OUT_DIR,
    RARE_CLASS_THRESHOLD,
    ensure_inputs,
    markdown_table,
    parse_args,
    read_class_names,
    setup_logging,
)

LOGGER = setup_logging("07_report")


def main() -> None:
    parse_args("Tạo class mapping và báo cáo tổng kết Stage 2.")
    ensure_inputs()
    annotations = pd.read_csv(OUT_DIR / "annotations_fixed.csv", encoding="utf-8-sig")
    manifest = pd.read_csv(OUT_DIR / "split_manifest.csv", encoding="utf-8-sig")
    names_vi = read_class_names(CLASS_NAMES_VI_PATH)
    names_en = read_class_names(CLASS_NAMES_EN_PATH)
    class_ids = sorted(set(range(max(len(names_vi), len(names_en)))) |
                       set(annotations["class_id"].astype(int)))
    annotations = annotations.merge(
        manifest[["filename", "split"]], on="filename", how="left",
        suffixes=("", "_manifest"),
    )
    mappings = []
    for class_id in class_ids:
        rows = annotations[annotations["class_id"] == class_id]
        result = {
            "class_id": class_id,
            "name_vi": names_vi[class_id] if class_id < len(names_vi) else "",
            "name_en": names_en[class_id] if class_id < len(names_en) else "",
            "total_images": int(rows["filename"].nunique()),
            "total_bboxes": int(len(rows)),
            "is_rare": int(rows["filename"].nunique()) < RARE_CLASS_THRESHOLD,
        }
        for split in ("train", "val", "test"):
            subset = rows[rows["split"] == split]
            result[f"{split}_images"] = int(subset["filename"].nunique())
            result[f"{split}_bboxes"] = int(len(subset))
        result["missing_val"] = result["val_bboxes"] == 0
        result["missing_test"] = result["test_bboxes"] == 0
        mappings.append(result)
    mapping = pd.DataFrame(mappings)
    mapping.to_csv(OUT_DIR / "class_mapping.csv", index=False, encoding="utf-8-sig")
    mapping.to_csv(
        OUT_DIR.parent / "class_mapping.csv",
        index=False, encoding="utf-8-sig",
    )

    warnings = []
    rare = mapping[mapping["is_rare"].astype(bool)]
    if not rare.empty:
        warnings.append(
            f"{len(rare)} lớp hiếm (<{RARE_CLASS_THRESHOLD} ảnh): "
            + ", ".join(f"{row.class_id} {row.name_vi}" for row in rare.itertuples())
        )
    missing = mapping[mapping["missing_val"] | mapping["missing_test"]]
    if not missing.empty:
        warnings.append(
            "Lớp thiếu bbox ở validation/test: "
            + ", ".join(
                f"{row.class_id} {row.name_vi} "
                f"(val={row.missing_val}, test={row.missing_test})"
                for row in missing.itertuples()
            )
        )

    fixes_path = OUT_DIR / "bbox_fixes.csv"
    if fixes_path.exists():
        fixes = pd.read_csv(fixes_path, encoding="utf-8-sig")
        affected = fixes[fixes["filename"].astype(str).str.lower() == "0248.jpg"]
        if not affected.empty:
            maximum = float(affected["max_overflow_px"].max())
            warnings.append(
                f"0248.jpg có bbox vượt biên tối đa {maximum:.0f}px; cần xem lại bằng mắt "
                "trước khi chốt dữ liệu."
            )

    fixed_rows = len(annotations)
    tiny_count = int(annotations["is_tiny"].astype(bool).sum())
    crop_manifest_path = OUT_DIR / "classification_manifest.csv"
    crop_count = 0
    rejected_count = 0
    if crop_manifest_path.exists():
        crops = pd.read_csv(crop_manifest_path, encoding="utf-8-sig")
        crop_count = len(crops)
    rejected_path = OUT_DIR / "classification_rejected_boxes.csv"
    if rejected_path.exists():
        rejected_count = len(pd.read_csv(rejected_path, encoding="utf-8-sig"))

    group_sizes = pd.read_csv(OUT_DIR / "image_groups.csv", encoding="utf-8-sig")[
        "group_size"
    ]
    group_count = pd.read_csv(OUT_DIR / "image_groups.csv", encoding="utf-8-sig")[
        "group_id"
    ].nunique()
    augmentation_lines = [
        f"- Crop pad: {CROP_PAD_RATIO:.0%}; kích thước crop: {CROP_SIZES}.",
        "- Augmentation chỉ áp dụng cho train; không dùng horizontal/vertical flip.",
        "- Phép biến đổi: rotate ±10°, brightness/contrast, gamma, affine, Gaussian noise, "
        "motion blur, perspective nhẹ và image compression.",
    ]
    ablation_path = OUT_DIR / "ablation_conclusion.md"
    ablation_text = (
        ablation_path.read_text(encoding="utf-8")
        if ablation_path.exists()
        else "Ablation chưa chạy hoặc chưa có kết quả."
    )
    split_report = OUT_DIR / "split_report.md"
    split_excerpt = (
        split_report.read_text(encoding="utf-8")
        if split_report.exists()
        else "Chưa có báo cáo split."
    )
    cleaning_report = OUT_DIR / "cleaning_report.md"
    cleaning_excerpt = (
        cleaning_report.read_text(encoding="utf-8")
        if cleaning_report.exists()
        else "Chưa có báo cáo clean/group."
    )
    crop_by_class = (
        crops.groupby("class_id").size().rename("crop_count").reset_index()
        if crop_manifest_path.exists() else pd.DataFrame()
    )

    lines = [
        "# Báo cáo tiền xử lý — Giai đoạn 2",
        "",
        "## Tóm tắt đầu ra",
        "",
        f"- Bbox sau clean/group: **{fixed_rows:,}**.",
        f"- Bbox đã đánh dấu tiny (giữ detection): **{tiny_count:,}**.",
        f"- Bbox bị loại khỏi classification do nhỏ: **{rejected_count:,}**.",
        f"- Crop classification sinh ra trên mọi kích thước: **{crop_count:,}**.",
        f"- Số group frame: **{group_count:,}**; nhóm lớn nhất: "
        f"**{int(group_sizes.max()) if not group_sizes.empty else 0} ảnh**.",
        "",
        "## Phân bố lớp",
        "",
        markdown_table(mapping, index=False),
        "",
        "## Số crop theo class",
        "",
        markdown_table(crop_by_class, index=False),
        "",
        "## Cấu hình augmentation",
        "",
        *augmentation_lines,
        "",
        "## Kết quả ablation",
        "",
        ablation_text,
        "",
        "## Kiểm tra leakage và split",
        "",
        split_excerpt,
        "",
        "## Làm sạch và group",
        "",
        cleaning_excerpt,
        "",
        "## Cảnh báo cần rà soát",
        "",
        *(
            [f"- {warning}" for warning in warnings]
            if warnings else ["- Không có cảnh báo class hoặc bbox ưu tiên."]
        ),
        "",
        "## Quy tắc dùng dữ liệu",
        "",
        "- Chỉ dùng `split` mới trong `split_manifest.csv`; `split_original` chỉ để so sánh.",
        "- Detection dùng toàn bộ bbox đã clip, gồm cả bbox tiny.",
        "- Classification chỉ dùng crop không tiny; HOG/SVC dùng 64×64 grayscale và cấu hình HOG trong `classification/64/hog_config.json`.",
        "- File `data.yaml` trỏ tới bộ detection mới; không dùng split cũ để đánh giá.",
    ]
    (OUT_DIR / "preprocessing_report.md").write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info(
        "Báo cáo hoàn tất: %d classes, %d bbox, %d crop, %d cảnh báo.",
        len(mapping), fixed_rows, crop_count, len(warnings),
    )


if __name__ == "__main__":
    main()

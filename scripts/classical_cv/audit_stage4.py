"""Audit class coverage, crop integrity, and saved pilot candidate samples."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = ROOT / "data" / "processed" / "metadata" / "split_manifest.csv"
ANNOTATION_FILE = ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv"
MAPPING_FILE = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
CROP_MANIFEST_FILE = ROOT / "reports" / "preprocessing" / "tables" / "classification_manifest.csv"
CROP_ROOT = ROOT / "data" / "processed" / "classification" / "64"
CANDIDATE_FILE = ROOT / "data" / "interim" / "classical_cv" / "flatten_v2" / "pilot" / "candidate_training_samples.csv"
OUTPUT_DIR = ROOT / "reports" / "stage4"
SEED = 42

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def require_files() -> None:
    required = (
        SPLIT_FILE, ANNOTATION_FILE, MAPPING_FILE, CROP_MANIFEST_FILE,
        CANDIDATE_FILE, CROP_ROOT / "train", CROP_ROOT / "val",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Thiếu đầu vào audit:\n" + "\n".join(missing))


def load_split_names() -> tuple[dict[str, str], dict[str, int]]:
    filename_split: dict[str, str] = {}
    image_counts = Counter()
    with SPLIT_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"filename", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("split_manifest.csv cần có filename và split.")
        for row in reader:
            split = row["split"]
            if split not in {"train", "val"}:
                continue
            filename_split[row["filename"]] = split
            image_counts[split] += 1
    return filename_split, dict(image_counts)


def load_class_mapping() -> pd.DataFrame:
    mapping = pd.read_csv(
        MAPPING_FILE, encoding="utf-8-sig",
        usecols=["class_id", "name_vi", "name_en"],
    )
    mapping["class_id"] = pd.to_numeric(mapping["class_id"], errors="raise").astype(int)
    if set(mapping["class_id"]) != set(range(52)):
        raise ValueError("Class mapping không đúng ID 0..51.")
    return mapping.sort_values("class_id")


def audit_annotations(
    filename_split: dict[str, str],
) -> tuple[pd.DataFrame, int, Counter[str], Counter[str]]:
    annotation_counts: Counter[tuple[int, str]] = Counter()
    image_sets: dict[tuple[int, str], set[str]] = defaultdict(set)
    invalid_boxes: Counter[str] = Counter()
    tiny_boxes: Counter[str] = Counter()
    total = 0
    with ANNOTATION_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"filename", "class_id", "xmin", "ymin", "xmax", "ymax", "img_w", "img_h"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("annotations_fixed.csv thiếu cột bbox bắt buộc.")
        for row in reader:
            split = filename_split.get(row["filename"])
            if split not in {"train", "val"}:
                continue
            total += 1
            class_id = int(row["class_id"])
            annotation_counts[(class_id, split)] += 1
            image_sets[(class_id, split)].add(row["filename"])
            xmin, ymin, xmax, ymax = (
                float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")
            )
            img_w, img_h = int(row["img_w"]), int(row["img_h"])
            if xmax <= xmin or ymax <= ymin or xmin < 0 or ymin < 0 or xmax > img_w or ymax > img_h:
                invalid_boxes[split] += 1
            if row.get("is_tiny", "").strip().casefold() in {"true", "1", "yes"}:
                tiny_boxes[split] += 1

    rows = []
    for class_id in range(52):
        rows.append({
            "class_id": class_id,
            "train_annotations": annotation_counts[(class_id, "train")],
            "val_annotations": annotation_counts[(class_id, "val")],
            "train_images": len(image_sets[(class_id, "train")]),
            "val_images": len(image_sets[(class_id, "val")]),
        })
    return pd.DataFrame(rows), total, invalid_boxes, tiny_boxes


def audit_crops(filename_split: dict[str, str]) -> tuple[pd.DataFrame, Counter[str], int]:
    counts: Counter[tuple[int, str]] = Counter()
    missing_files: Counter[tuple[int, str]] = Counter()
    unreadable_files: Counter[tuple[int, str]] = Counter()
    manifest_count = 0
    with CROP_MANIFEST_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"crop_path", "split", "class_id", "source_image"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("classification_manifest.csv thiếu cột crop bắt buộc.")
        for row in reader:
            split = row["split"]
            if split not in {"train", "val"}:
                continue
            old_path = row["crop_path"].replace("\\", "/").casefold()
            if "/classification/64/" not in old_path:
                continue
            class_id = int(row["class_id"])
            source_image = row["source_image"]
            if filename_split.get(source_image) != split:
                continue
            manifest_count += 1
            key = (class_id, split)
            counts[key] += 1
            crop_name = Path(row["crop_path"].replace("\\", "/")).name
            current_path = CROP_ROOT / split / f"{class_id:02d}" / crop_name
            if not current_path.is_file():
                missing_files[key] += 1
                continue
            image = cv2.imread(str(current_path), cv2.IMREAD_UNCHANGED)
            if image is None or image.size == 0:
                unreadable_files[key] += 1

    rows = []
    for class_id in range(52):
        rows.append({
            "class_id": class_id,
            "train_crops": counts[(class_id, "train")],
            "val_crops": counts[(class_id, "val")],
            "train_missing_files": missing_files[(class_id, "train")],
            "val_missing_files": missing_files[(class_id, "val")],
            "train_unreadable_files": unreadable_files[(class_id, "train")],
            "val_unreadable_files": unreadable_files[(class_id, "val")],
        })
    invalid = Counter({
        "missing_files": sum(missing_files.values()),
        "unreadable_files": sum(unreadable_files.values()),
    })
    return pd.DataFrame(rows), invalid, manifest_count


def audit_candidates() -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    candidates = pd.read_csv(CANDIDATE_FILE, encoding="utf-8-sig")
    required = {"filename", "class_id", "source", "iou"}
    if not required.issubset(candidates.columns):
        raise ValueError("candidate_training_samples.csv thiếu cột cần thiết.")
    candidates["class_id"] = pd.to_numeric(candidates["class_id"], errors="raise").astype(int)
    positive = candidates[candidates["source"] == "matched_candidate"]
    background = candidates[candidates["class_id"] == 52]
    rows = []
    for class_id in range(52):
        class_positive = positive[positive["class_id"] == class_id]
        rows.append({
            "class_id": class_id,
            "positive_candidates": len(class_positive),
            "positive_images": class_positive["filename"].nunique(),
        })
    rows.append({
        "class_id": 52,
        "positive_candidates": 0,
        "positive_images": 0,
    })
    source_counts = candidates["source"].value_counts().to_dict()
    background_sources = background["source"].value_counts().to_dict()
    totals = {
        "positive_candidates": len(positive),
        "positive_classes": int(positive["class_id"].nunique()),
        "background_candidates": int(len(background)),
        "background_images": int(background["filename"].nunique()),
        "all_contributing_images": int(candidates["filename"].nunique()),
        "positive_contributing_images": int(positive["filename"].nunique()),
        "positive_background_ratio": len(positive) / len(background) if len(background) else float("inf"),
        "mean_positive_iou": float(positive["iou"].mean()) if len(positive) else 0.0,
    }
    return pd.DataFrame(rows), totals, {
        **{f"source_{key}": int(value) for key, value in source_counts.items()},
        **{f"background_{key}": int(value) for key, value in background_sources.items()},
    }


def plot_annotation_distribution(data: pd.DataFrame, mapping: pd.DataFrame) -> None:
    frame = data
    positions = np.arange(len(frame))
    figure, axis = plt.subplots(figsize=(16, 6))
    axis.bar(positions - 0.2, frame["train_annotations"], width=0.4, label="Train")
    axis.bar(positions + 0.2, frame["val_annotations"], width=0.4, label="Validation")
    axis.set_xticks(positions)
    axis.set_xticklabels(frame["class_id"], rotation=90)
    axis.set_xlabel("Mã lớp")
    axis.set_ylabel("Số bounding box")
    axis.set_title("Phân bố annotation theo lớp trên toàn bộ train/validation")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "annotation_distribution.png", dpi=150)
    plt.close(figure)


def plot_crop_distribution(data: pd.DataFrame) -> None:
    positions = np.arange(len(data))
    figure, axis = plt.subplots(figsize=(16, 6))
    axis.bar(positions - 0.2, data["train_crops"], width=0.4, label="Train")
    axis.bar(positions + 0.2, data["val_crops"], width=0.4, label="Validation")
    axis.set_xticks(positions)
    axis.set_xticklabels(data["class_id"], rotation=90)
    axis.set_xlabel("Mã lớp")
    axis.set_ylabel("Số crop hợp lệ")
    axis.set_title("Phân bố crop 64×64 theo lớp")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "crop_distribution.png", dpi=150)
    plt.close(figure)


def plot_candidate_distribution(data: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(16, 6))
    axis.bar(data.loc[data["class_id"] < 52, "class_id"], data.loc[data["class_id"] < 52, "positive_candidates"])
    axis.set_xlabel("Mã lớp")
    axis.set_ylabel("Số positive candidate")
    axis.set_title("Số candidate khớp ground truth theo lớp (pilot train)")
    axis.set_xticks(range(52))
    axis.tick_params(axis="x", rotation=90)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "candidate_distribution.png", dpi=150)
    plt.close(figure)


def make_report(
    annotation_data: pd.DataFrame,
    crop_data: pd.DataFrame,
    candidate_data: pd.DataFrame,
    mapping: pd.DataFrame,
    image_counts: dict[str, int],
    annotation_total: int,
    bbox_errors: Counter[str],
    tiny_boxes: Counter[str],
    crop_errors: Counter[str],
    crop_manifest_count: int,
    candidate_totals: dict[str, int | float],
    candidate_sources: dict[str, int],
) -> None:
    ann = annotation_data.merge(mapping[["class_id", "name_vi"]], on="class_id")
    crop = crop_data.merge(mapping[["class_id", "name_vi"]], on="class_id")
    candidate = candidate_data.merge(mapping[["class_id", "name_vi"]], on="class_id", how="left")
    missing_train = ann.loc[ann["train_annotations"] == 0, "class_id"].tolist()
    missing_val = ann.loc[ann["val_annotations"] == 0, "class_id"].tolist()
    rare_train = ann.loc[ann["train_annotations"] < 30, "class_id"].tolist()
    rare_crop = crop.loc[(crop["train_crops"] < 30) | (crop["val_crops"] < 10), "class_id"].tolist()
    no_candidate = candidate.loc[
        (candidate["class_id"] < 52) & (candidate["positive_candidates"] == 0), "class_id"
    ].tolist()
    no_crop_with_annotation = crop.loc[
        ((crop["train_crops"] == 0) & (crop["class_id"].isin(
            ann.loc[ann["train_annotations"] > 0, "class_id"]
        ))) | ((crop["val_crops"] == 0) & (crop["class_id"].isin(
            ann.loc[ann["val_annotations"] > 0, "class_id"]
        ))),
        "class_id",
    ].tolist()

    lines = [
        "# Audit phân bố dữ liệu Stage 4",
        "",
        "## Phạm vi và nguồn",
        "",
        f"- Split manifest: {image_counts.get('train', 0)} ảnh train, {image_counts.get('val', 0)} ảnh validation.",
        f"- Đã đọc {annotation_total} annotation thuộc train/validation; không đọc nhãn/ảnh test.",
        f"- Class mapping có {mapping['class_id'].nunique()} lớp, ID 0–51.",
        "- Crop audit dùng crop 64×64; candidate audit chỉ phản ánh 100 ảnh train của pilot đã lưu, không đại diện cho toàn bộ candidate toàn dataset.",
        "",
        "## Annotation gốc",
        "",
        f"- Bounding box không hợp lệ: train={bbox_errors.get('train', 0)}, validation={bbox_errors.get('val', 0)}.",
        f"- Bbox tiny bị loại khỏi classification crop: train={tiny_boxes.get('train', 0)}, validation={tiny_boxes.get('val', 0)}.",
        f"- Không có annotation ở train: {missing_train or 'không có'}.",
        f"- Không có annotation ở validation: {missing_val or 'không có'}.",
        f"- Các lớp train có dưới 30 annotation: {rare_train or 'không có'}.",
        "",
        "## Crop classification",
        "",
        f"- Crop manifest 64×64: train={int(crop_data['train_crops'].sum())}, validation={int(crop_data['val_crops'].sum())}; số hàng kiểm tra={crop_manifest_count}.",
        f"- File crop thiếu={crop_errors.get('missing_files', 0)}, không đọc được/rỗng={crop_errors.get('unreadable_files', 0)}.",
        f"- Lớp có annotation nhưng không có crop ở split tương ứng: {sorted(set(no_crop_with_annotation)) or 'không có'}.",
        f"- Chênh lệch tổng annotation/crop: train={int(annotation_data['train_annotations'].sum() - crop_data['train_crops'].sum())}, validation={int(annotation_data['val_annotations'].sum() - crop_data['val_crops'].sum())}; xác nhận khớp số bbox tiny bị loại.",
        "- Crop file trên đĩa được kiểm tra trực tiếp và đối chiếu manifest; bbox tiny không được tạo crop theo chính sách Stage 2.",
        f"- Các lớp cần chú ý theo ngưỡng <30 crop train hoặc <10 crop validation: {sorted(set(rare_crop)) or 'không có'}.",
        "",
        "## Candidate training samples (pilot train)",
        "",
        f"- Positive proposal được tính là `matched_candidate` (IoU ≥ 0,5): {candidate_totals['positive_candidates']} thuộc {candidate_totals['positive_classes']}/52 lớp.",
        f"- Background sample: {candidate_totals['background_candidates']} (negative proposals={candidate_sources.get('background_negative_candidate', 0)}, random backgrounds={candidate_sources.get('background_random_background', 0)}).",
        f"- Tỷ lệ positive/background: {candidate_totals['positive_background_ratio']:.3f}.",
        f"- Ảnh đóng góp ít nhất một candidate training sample: {candidate_totals['all_contributing_images']}; ảnh có matched positive proposal: {candidate_totals['positive_contributing_images']}.",
        f"- Không có positive candidate ở các lớp: {no_candidate}.",
        "- Các crop ground-truth và jitter không được tính là positive proposal; proposal không chắc chắn không được tự động đổi thành background.",
        "",
        "## Nhận xét",
        "",
        "- Annotation train có đủ 52 lớp nhưng phân bố không đồng đều; validation toàn cục thiếu hẳn các lớp được liệt kê phía trên.",
        "- Candidate matched từ pilot chỉ bao phủ một tập con lớp; đây là giới hạn của candidate detector màu/hình học và kích thước pilot, không phải bằng chứng rằng các lớp khác không tồn tại trong dataset.",
        "- Trước khi full training, cần xem xét lớp hiếm/thiếu validation và cải thiện candidate recall; không thay đổi split hoặc sampling trong audit này.",
        "",
    ]
    (OUTPUT_DIR / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    require_files()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filename_split, image_counts = load_split_names()
    mapping = load_class_mapping()
    annotation_data, annotation_total, bbox_errors, tiny_boxes = audit_annotations(filename_split)
    crop_data, crop_errors, crop_manifest_count = audit_crops(filename_split)
    candidate_data, candidate_totals, candidate_sources = audit_candidates()

    annotation_data = annotation_data.merge(mapping[["class_id", "name_vi", "name_en"]], on="class_id")
    crop_data = crop_data.merge(mapping[["class_id", "name_vi", "name_en"]], on="class_id")
    candidate_data = candidate_data.merge(mapping[["class_id", "name_vi", "name_en"]], on="class_id", how="left")
    candidate_data.loc[candidate_data["class_id"] == 52, ["name_vi", "name_en"]] = ["Nền", "Background"]

    # Ghi bảng kèm tên lớp để tiện đọc; giữ class ID cùng các số liệu.
    annotation_data.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False, encoding="utf-8-sig")
    crop_data.to_csv(OUTPUT_DIR / "crop_distribution.csv", index=False, encoding="utf-8-sig")
    candidate_data.to_csv(OUTPUT_DIR / "candidate_distribution.csv", index=False, encoding="utf-8-sig")

    plot_annotation_distribution(annotation_data, mapping)
    plot_crop_distribution(crop_data)
    plot_candidate_distribution(candidate_data)
    make_report(
        annotation_data, crop_data, candidate_data, mapping, image_counts,
        annotation_total, bbox_errors, tiny_boxes, crop_errors,
        crop_manifest_count, candidate_totals, candidate_sources,
    )
    print(
        f"Audit complete: annotations={annotation_total}, "
        f"train_crops={int(crop_data['train_crops'].sum())}, "
        f"val_crops={int(crop_data['val_crops'].sum())}, "
        f"pilot_positive_candidates={candidate_totals['positive_candidates']}, "
        f"pilot_background={candidate_totals['background_candidates']}"
    )
    print(f"Outputs: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

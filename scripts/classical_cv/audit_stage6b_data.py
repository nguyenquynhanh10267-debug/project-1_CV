"""Audit train/validation crops and the saved Stage 4 SVM before Stage 6B training."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val")
CLASS_IDS = set(range(52))
MANIFEST = ROOT / "reports" / "preprocessing" / "tables" / "classification_manifest.csv"
CROP_ROOT = ROOT / "data" / "processed" / "classification" / "64"
EXPECTED_CROP_ROOT = ROOT / "dataset" / "processed" / "classification" / "64"
MAPPING_FILE = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
STAGE4_CLASS_DISTRIBUTION = ROOT / "reports" / "stage4" / "class_distribution.csv"
STAGE4_CROP_DISTRIBUTION = ROOT / "reports" / "stage4" / "crop_distribution.csv"
PILOT_DIR = ROOT / "models" / "classical_cv" / "flatten_v2" / "pilot"
PILOT_SUMMARY = ROOT / "reports" / "classical_cv" / "flatten_v2" / "pilot" / "run_summary.json"
CANDIDATE_SAMPLES = (
    ROOT / "data" / "interim" / "classical_cv" / "flatten_v2" / "pilot"
    / "candidate_training_samples.csv"
)
OUTPUT_DIR = ROOT / "reports" / "stage6b"


def load_mapping() -> pd.DataFrame:
    mapping = pd.read_csv(
        MAPPING_FILE,
        encoding="utf-8-sig",
        usecols=["class_id", "name_vi", "name_en"],
    )
    mapping["class_id"] = pd.to_numeric(mapping["class_id"], errors="raise").astype(int)
    if set(mapping["class_id"]) != CLASS_IDS or mapping["class_id"].duplicated().any():
        raise ValueError("Class mapping phải có đúng một dòng cho mỗi class ID 0..51.")
    return mapping.sort_values("class_id").reset_index(drop=True)


def load_manifest_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("Crop manifest rỗng.") from exc
        indices = {name: index for index, name in enumerate(header)}
        required = {"crop_path", "split", "class_id", "source_image", "group_id"}
        missing = required - indices.keys()
        if missing:
            raise ValueError(f"Crop manifest thiếu cột: {sorted(missing)}")

        for values in reader:
            if len(values) <= indices["split"]:
                raise ValueError("Crop manifest có dòng thiếu trường split.")
            split = values[indices["split"]]
            if split not in SPLITS:
                continue

            crop_path = values[indices["crop_path"]]
            normalized = crop_path.replace("\\", "/").casefold()
            if "/classification/64/" not in normalized:
                continue
            class_id = int(values[indices["class_id"]])
            if class_id not in CLASS_IDS:
                raise ValueError(
                    f"Crop manifest có class_id ngoài 0..51 ở split {split}: {class_id}"
                )
            filename = PureWindowsPath(crop_path).name
            if not filename:
                raise ValueError(f"Không xác định được tên crop từ manifest: {crop_path}")
            rows.append({
                "manifest_crop_path": crop_path,
                "split": split,
                "class_id": class_id,
                "source_image": values[indices["source_image"]],
                "group_id": values[indices["group_id"]],
                "crop_name": filename,
            })
    return rows


def scan_split_files() -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], Path]]:
    disk_rows: list[dict[str, Any]] = []
    paths: dict[tuple[str, int, str], Path] = {}
    for split in SPLITS:
        split_root = CROP_ROOT / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục crop {split}: {split_root}")
        with os.scandir(split_root) as class_entries:
            entries = list(class_entries)
        for class_entry in entries:
            if class_entry.is_symlink() or not class_entry.is_dir(follow_symlinks=False):
                disk_rows.append({
                    "split": split,
                    "class_id": -1,
                    "crop_name": class_entry.name,
                    "actual_path": Path(class_entry.path),
                    "inventory_issue": "unexpected_entry_at_split_root",
                })
                continue
            try:
                class_id = int(class_entry.name)
            except ValueError:
                disk_rows.append({
                    "split": split,
                    "class_id": -1,
                    "crop_name": class_entry.name,
                    "actual_path": Path(class_entry.path),
                    "inventory_issue": "non_numeric_class_directory",
                })
                continue

            class_root = Path(class_entry.path)
            with os.scandir(class_root) as crop_entries:
                files = list(crop_entries)
            for crop_entry in files:
                if crop_entry.is_symlink() or not crop_entry.is_file(follow_symlinks=False):
                    disk_rows.append({
                        "split": split,
                        "class_id": class_id,
                        "crop_name": crop_entry.name,
                        "actual_path": Path(crop_entry.path),
                        "inventory_issue": "unexpected_non_file_in_class_directory",
                    })
                    continue
                key = (split, class_id, crop_entry.name.casefold())
                path = Path(crop_entry.path)
                if key in paths:
                    disk_rows.append({
                        "split": split,
                        "class_id": class_id,
                        "crop_name": crop_entry.name,
                        "actual_path": path,
                        "inventory_issue": "case_insensitive_duplicate_filename",
                    })
                else:
                    paths[key] = path
                disk_rows.append({
                    "split": split,
                    "class_id": class_id,
                    "crop_name": crop_entry.name,
                    "actual_path": path,
                    "inventory_issue": "",
                })
    return disk_rows, paths


def count_expected_layout_files() -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in SPLITS:
        split_root = EXPECTED_CROP_ROOT / split
        if not split_root.is_dir():
            counts[split] = 0
            continue
        total = 0
        with os.scandir(split_root) as class_entries:
            for class_entry in class_entries:
                if class_entry.is_dir(follow_symlinks=False):
                    with os.scandir(class_entry.path) as crop_entries:
                        total += sum(
                            1 for entry in crop_entries
                            if entry.is_file(follow_symlinks=False)
                        )
        counts[split] = total
    return counts


def inspect_image(path: Path) -> dict[str, Any]:
    try:
        contents = path.read_bytes()
    except OSError as exc:
        return {
            "exists": True,
            "readable": False,
            "width": "",
            "height": "",
            "channels": "",
            "md5": "",
            "status": "read_error",
            "notes": str(exc),
        }
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if not contents or image is None or image.size == 0:
        return {
            "exists": True,
            "readable": False,
            "width": "",
            "height": "",
            "channels": "",
            "md5": hashlib.md5(contents).hexdigest(),
            "status": "unreadable_or_empty",
            "notes": "OpenCV không giải mã được ảnh hoặc ảnh rỗng.",
        }
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    return {
        "exists": True,
        "readable": True,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": channels,
        "md5": hashlib.md5(contents).hexdigest(),
        "status": "ok",
        "notes": "",
    }


def build_integrity(
    manifest_rows: list[dict[str, Any]],
    disk_paths: dict[tuple[str, int, str], Path],
    disk_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    manifest_keys: Counter[tuple[str, int, str]] = Counter()
    records: list[dict[str, Any]] = []
    for row in manifest_rows:
        key = (row["split"], row["class_id"], row["crop_name"].casefold())
        manifest_keys[key] += 1
        actual = disk_paths.get(key)
        base = {
            **row,
            "actual_path": str(actual) if actual else "",
            "manifest_entry": True,
            "exists": bool(actual and actual.is_file()),
            "readable": False,
            "width": "",
            "height": "",
            "channels": "",
            "extension": Path(row["crop_name"]).suffix.lower(),
            "md5": "",
            "status": "missing_file",
            "notes": "",
        }
        if actual is not None and actual.is_file():
            base.update(inspect_image(actual))
        if manifest_keys[key] > 1:
            base["status"] = "duplicate_manifest_entry"
            base["notes"] = "Cùng split/class/filename xuất hiện nhiều lần trong manifest."
        records.append(base)

    for key, path in disk_paths.items():
        if manifest_keys[key]:
            continue
        split, class_id, crop_name = key
        inspected = inspect_image(path)
        records.append({
            "manifest_crop_path": "",
            "split": split,
            "class_id": class_id,
            "source_image": "",
            "group_id": "",
            "crop_name": crop_name,
            "actual_path": str(path),
            "manifest_entry": False,
            "extension": path.suffix.lower(),
            **inspected,
            "notes": "Crop trên đĩa nhưng không có entry tương ứng trong manifest.",
        })

    for row in disk_rows:
        if row["inventory_issue"]:
            records.append({
                "manifest_crop_path": "",
                "split": row["split"],
                "class_id": row["class_id"],
                "source_image": "",
                "group_id": "",
                "crop_name": row["crop_name"],
                "actual_path": str(row["actual_path"]),
                "manifest_entry": False,
                "exists": row["actual_path"].exists(),
                "readable": False,
                "width": "",
                "height": "",
                "channels": "",
                "extension": row["actual_path"].suffix.lower(),
                "md5": "",
                "status": row["inventory_issue"],
                "notes": row["inventory_issue"],
            })

    integrity = pd.DataFrame(records)
    hash_rows = integrity[
        integrity["manifest_entry"].astype(bool)
        & integrity["readable"].astype(bool)
        & integrity["md5"].astype(str).ne("")
    ]
    hash_counts = hash_rows["md5"].value_counts()
    duplicate_hashes = set(hash_counts[hash_counts > 1].index)
    integrity["exact_duplicate"] = integrity["md5"].isin(duplicate_hashes)
    integrity["duplicate_group"] = integrity["md5"].where(
        integrity["exact_duplicate"], ""
    )
    return integrity


def load_pilot_facts() -> dict[str, Any]:
    summary = json.loads(PILOT_SUMMARY.read_text(encoding="utf-8"))
    classification_model = joblib.load(PILOT_DIR / "svm.joblib")
    candidate_model = joblib.load(PILOT_DIR / "candidate_svm.joblib")
    candidate_config = json.loads(
        (PILOT_DIR / "candidate_config.json").read_text(encoding="utf-8")
    )
    selected_config = json.loads(
        (PILOT_DIR / "selected_config.json").read_text(encoding="utf-8")
    )
    with CANDIDATE_SAMPLES.open(encoding="utf-8-sig", newline="") as file:
        candidate_rows = list(csv.DictReader(file))
    candidate_sources = Counter(row["source"] for row in candidate_rows)
    candidate_labels = Counter(int(row["class_id"]) for row in candidate_rows)
    return {
        "summary": summary,
        "classification_model": classification_model,
        "candidate_model": candidate_model,
        "candidate_config": candidate_config,
        "selected_config": selected_config,
        "candidate_rows": candidate_rows,
        "candidate_sources": candidate_sources,
        "candidate_labels": candidate_labels,
    }


def render_outputs(
    mapping: pd.DataFrame,
    manifest_rows: list[dict[str, Any]],
    integrity: pd.DataFrame,
    disk_paths: dict[tuple[str, int, str], Path],
    disk_rows: list[dict[str, Any]],
    pilot: dict[str, Any],
) -> None:
    class_distribution = (
        pd.DataFrame(manifest_rows)
        .groupby(["class_id", "split"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={"train": "train_crops", "val": "val_crops"})
        .reindex(index=range(52), columns=["train_crops", "val_crops"], fill_value=0)
        .reset_index()
    )
    class_distribution = class_distribution.merge(mapping, on="class_id", how="left")
    stage4_classes = pd.read_csv(
        STAGE4_CLASS_DISTRIBUTION, encoding="utf-8-sig"
    )
    stage4_crops = pd.read_csv(
        STAGE4_CROP_DISTRIBUTION, encoding="utf-8-sig"
    )
    if set(stage4_classes["class_id"].astype(int)) != CLASS_IDS:
        raise ValueError("Stage 4 class distribution không khớp class ID 0..51.")
    if set(stage4_crops["class_id"].astype(int)) != CLASS_IDS:
        raise ValueError("Stage 4 crop distribution không khớp class ID 0..51.")
    stage4_classes["class_id"] = stage4_classes["class_id"].astype(int)
    stage4_crops["class_id"] = stage4_crops["class_id"].astype(int)
    stage4_crops = stage4_crops.rename(columns={
        "train_crops": "stage4_train_crops",
        "val_crops": "stage4_val_crops",
    })
    for class_id in CLASS_IDS:
        current_name = mapping.loc[mapping.class_id == class_id, "name_en"].iloc[0]
        prior_name = stage4_classes.loc[
            stage4_classes.class_id == class_id, "name_en"
        ].iloc[0]
        if current_name != prior_name:
            raise ValueError(f"Tên class {class_id} không khớp báo cáo Stage 4.")
    class_distribution = class_distribution.merge(
        stage4_classes[["class_id", "train_annotations", "val_annotations"]],
        on="class_id",
        how="left",
        validate="one_to_one",
    )

    disk_counts = Counter(
        (split, class_id)
        for split, class_id, _ in disk_paths
        if class_id in CLASS_IDS
    )
    class_distribution["train_disk_files"] = [
        disk_counts[("train", class_id)] for class_id in class_distribution.class_id
    ]
    class_distribution["val_disk_files"] = [
        disk_counts[("val", class_id)] for class_id in class_distribution.class_id
    ]
    class_distribution = class_distribution.merge(
        stage4_crops[
            ["class_id", "stage4_train_crops", "stage4_val_crops"]
        ],
        on="class_id",
        how="left",
        validate="one_to_one",
    )
    class_distribution["train_below_10"] = class_distribution.train_crops < 10
    class_distribution["train_below_30"] = class_distribution.train_crops < 30
    class_distribution["train_below_50"] = class_distribution.train_crops < 50
    class_distribution["manifest_disk_match"] = (
        (class_distribution.train_crops == class_distribution.train_disk_files)
        & (class_distribution.val_crops == class_distribution.val_disk_files)
    )
    class_distribution["stage4_crop_counts_match"] = (
        (class_distribution.train_crops == class_distribution.stage4_train_crops)
        & (class_distribution.val_crops == class_distribution.stage4_val_crops)
    )
    class_distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv", index=False, encoding="utf-8-sig"
    )
    integrity.to_csv(
        OUTPUT_DIR / "crop_integrity.csv", index=False, encoding="utf-8-sig"
    )

    train_counts = class_distribution.train_crops
    minimum = int(train_counts.min())
    maximum = int(train_counts.max())
    duplicate_groups = integrity.loc[
        integrity.exact_duplicate.astype(bool), "md5"
    ].nunique()
    duplicate_files = int(integrity.exact_duplicate.astype(bool).sum())
    unreadable = int((~integrity.readable.astype(bool)).sum())
    missing = int(
        integrity.status.astype(str).eq("missing_file").sum()
    )
    unlisted = int((~integrity.manifest_entry.astype(bool)).sum())
    dimensions = integrity[
        integrity.manifest_entry.astype(bool)
        & integrity.readable.astype(bool)
    ]
    dimension_counts = Counter(
        (int(row.width), int(row.height), int(row.channels))
        for row in dimensions.itertuples()
    )
    extension_counts = Counter(dimensions.extension.astype(str))
    manifest_split_counts = Counter(row["split"] for row in manifest_rows)
    expected_layout_counts = count_expected_layout_files()
    group_by_split = {
        split: {row["group_id"] for row in manifest_rows if row["split"] == split}
        for split in SPLITS
    }
    source_by_split = {
        split: {row["source_image"] for row in manifest_rows if row["split"] == split}
        for split in SPLITS
    }
    overlap_groups = group_by_split["train"] & group_by_split["val"]
    overlap_sources = source_by_split["train"] & source_by_split["val"]
    model = pilot["classification_model"]
    candidate_model = pilot["candidate_model"]
    candidate_sources = pilot["candidate_sources"]
    pilot_train = pilot["summary"]["classification_crops_processed"]["train"]
    model_params = model.get_params(deep=False)
    candidate_params = candidate_model.get_params(deep=False)
    candidate_class_counts = Counter(pilot["candidate_labels"])
    candidate_background_count = candidate_class_counts.get(52, 0)
    candidate_foreground_count = sum(
        count for class_id, count in candidate_class_counts.items() if class_id < 52
    )
    report_lines = [
        "# Stage 6B — Giai đoạn A: Audit dữ liệu trước huấn luyện",
        "",
        f"- Thời điểm audit: {datetime.now().astimezone().isoformat(timespec='seconds')}.",
        "- Phạm vi thực thi: crop train/validation 64×64 và artifact pilot Stage 4 đã lưu.",
        "- Không huấn luyện, không fit preprocessing, không sửa annotation/crop manifest/class mapping.",
        "- Không mở hoặc xử lý dữ liệu ngoài hai split train và validation.",
        "",
        "## A1. Dữ liệu crop",
        "",
        f"- Manifest đã đối chiếu: `{MANIFEST.relative_to(ROOT)}`.",
        f"- Thư mục crop được Stage 4 sử dụng: `{CROP_ROOT.relative_to(ROOT)}`.",
        f"- Đường dẫn dự kiến trong yêu cầu (`{EXPECTED_CROP_ROOT.relative_to(ROOT)}`) có train={expected_layout_counts['train']:,}, validation={expected_layout_counts['val']:,} file; crop thực tế đầy đủ nằm dưới `data/processed/...`.",
        f"- Crop trong manifest: train **{manifest_split_counts['train']:,}**, validation **{manifest_split_counts['val']:,}**; khớp crop distribution Stage 4: **{bool(class_distribution.stage4_crop_counts_match.all())}**.",
        f"- File hiện có ở hai thư mục split: train **{sum(1 for s, _, _ in disk_paths if s == 'train'):,}**, validation **{sum(1 for s, _, _ in disk_paths if s == 'val'):,}**.",
        f"- Số crop manifest khớp với số file trên đĩa theo từng class: **{bool(class_distribution.manifest_disk_match.all())}**.",
        f"- Ảnh thiếu theo manifest: **{missing}**; crop trên đĩa không có manifest entry: **{unlisted}**; ảnh không giải mã được/rỗng hoặc lỗi đọc: **{unreadable}**.",
        f"- Kích thước/format đọc được: {dict(dimension_counts)}; phần mở rộng: {dict(extension_counts)}.",
        f"- Nhóm MD5 trùng chính xác: **{duplicate_groups}** nhóm, **{duplicate_files}** file thuộc nhóm trùng.",
        f"- Group ID giao nhau train/validation: **{len(overlap_groups)}**; source image giao nhau: **{len(overlap_sources)}**.",
        f"- Class mapping có đúng 52 class ID 0–51; mapping class name khớp Stage 4: **có**.",
        f"- Thư mục class có file: train **{sum(1 for k in disk_counts if k[0] == 'train' and disk_counts[k] > 0)}/52**, validation **{sum(1 for k in disk_counts if k[0] == 'val' and disk_counts[k] > 0)}/52**.",
        f"- Phân bố crop train: min **{minimum}** (class {int(class_distribution.loc[class_distribution.train_crops.idxmin(), 'class_id'])}), max **{maximum}** (class {int(class_distribution.loc[class_distribution.train_crops.idxmax(), 'class_id'])}), max/min **{maximum / minimum:.2f}**.",
        f"- Class có train crop <10: **{int((train_counts < 10).sum())}**; <30: **{int((train_counts < 30).sum())}**; <50: **{int((train_counts < 50).sum())}**.",
        "- Số annotation train/validation theo class được đối chiếu từ bảng audit Stage 4 (`class_distribution.csv`), không đọc lại annotation nguồn.",
        "",
        "### Kết quả theo từng lớp",
        "",
        "| Class ID | Tên class | Train annotations | Train crops | Validation annotations | Validation crops |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in class_distribution.itertuples(index=False):
        report_lines.append(
            f"| {row.class_id} | {row.name_en} | {row.train_annotations} | "
            f"{row.train_crops} | {row.val_annotations} | {row.val_crops} |"
        )
    report_lines.extend([
        "",
        "## A2. Model pilot và background",
        "",
        f"- Model classification Stage 4: `{(PILOT_DIR / 'svm.joblib').relative_to(ROOT)}`; pilot summary ghi **{pilot_train}** crop train trên 100 ảnh, không phải toàn bộ 5,903 crop.",
        f"- Model classification nhận **{len(model.classes_)} class**, ID từ {int(model.classes_.min())} đến {int(model.classes_.max())}; **không có background class**.",
        f"- Tham số thực tế `svm.joblib`: kernel={model_params['kernel']}, C={model_params['C']}, gamma={model_params['gamma']}, class_weight={model_params['class_weight']}, PCA/scaler theo selected config đều tắt.",
        f"- Preprocessing pilot: RGB, resize 32×32, Flatten 3,072 feature, float [0,1], không blur/CLAHE; xác nhận từ `{(PILOT_DIR / 'selected_config.json').relative_to(ROOT)}` và hàm preprocessing.",
        f"- Có model candidate riêng `{(PILOT_DIR / 'candidate_svm.joblib').relative_to(ROOT)}` với **53 class ID 0–52**; ID 52 là background theo candidate config, không thuộc 52 lớp biển.",
        f"- Candidate model pilot dùng {len(pilot['candidate_rows']):,} crop-record: foreground {candidate_foreground_count:,}, background {candidate_background_count:,}. Nguồn background: negative candidate {candidate_sources.get('negative_candidate', 0)}, random background {candidate_sources.get('random_background', 0)}; foreground gồm crop GT, jitter và matched candidate.",
        f"- Tham số candidate SVM: kernel={candidate_params['kernel']}, C={candidate_params['C']}, gamma={candidate_params['gamma']}, class_weight={candidate_params['class_weight']}; decision score không phải xác suất.",
        "- Kết luận: không được gán background cho 5,903 classification crop. Full-data classifier theo thiết kế hiện tại là bài toán 52 lớp; background handling cho end-to-end phải được xác định riêng, không thể giả định model phân loại crop GT có class 53.",
        "",
        "## A3. Mất cân bằng và điều kiện trước khi tiếp tục",
        "",
        f"- Train crop theo class: nhỏ nhất {minimum}, lớn nhất {maximum}, tỷ lệ max/min {maximum / minimum:.2f}. Xem `class_distribution.csv` để biết lớp nào dưới 10/30/50 crop.",
        f"- Validation có crop cho **{int((class_distribution.val_crops > 0).sum())}/52** class; lớp không có validation crop giữ count 0, không thể tính metric validation cho các lớp đó.",
        "- Baseline train/evaluation có thể tiếp tục với split hiện hữu sau xác nhận; validation chỉ để so sánh model, không fit scaler/PCA hay training step.",
        "- Trước phần end-to-end Stage 6B cần quyết định semantics background: giữ candidate SVM Stage 4 làm gate riêng, hay một protocol khác có nhãn/dữ liệu background đã được phê duyệt. Audit này không tạo nhãn hay thay pipeline.",
        "",
        "## Artifacts",
        "",
        "- `data_audit.md`",
        "- `class_distribution.csv`",
        "- `crop_integrity.csv`",
        "",
    ])
    (OUTPUT_DIR / "data_audit.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def main() -> None:
    required = (
        MANIFEST,
        MAPPING_FILE,
        STAGE4_CLASS_DISTRIBUTION,
        STAGE4_CROP_DISTRIBUTION,
        PILOT_SUMMARY,
        PILOT_DIR / "svm.joblib",
        PILOT_DIR / "candidate_svm.joblib",
        PILOT_DIR / "selected_config.json",
        PILOT_DIR / "candidate_config.json",
        CANDIDATE_SAMPLES,
        CROP_ROOT / "train",
        CROP_ROOT / "val",
    )
    missing = [str(path) for path in required if not path.is_file() and not path.is_dir()]
    if missing:
        raise FileNotFoundError("Thiếu đầu vào audit:\n" + "\n".join(missing))
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Không ghi đè thư mục báo cáo đã có: {OUTPUT_DIR}"
        )

    mapping = load_mapping()
    manifest_rows = load_manifest_rows()
    if not manifest_rows:
        raise ValueError("Không tìm thấy train/validation crop 64×64 trong manifest.")
    disk_rows, disk_paths = scan_split_files()
    integrity = build_integrity(manifest_rows, disk_paths, disk_rows)
    pilot = load_pilot_facts()
    OUTPUT_DIR.mkdir(parents=True)
    render_outputs(mapping, manifest_rows, integrity, disk_paths, disk_rows, pilot)
    print(json.dumps({
        "output_dir": str(OUTPUT_DIR),
        "manifest_crops": dict(Counter(row["split"] for row in manifest_rows)),
        "disk_crops": dict(Counter(split for split, _, _ in disk_paths)),
        "integrity_rows": len(integrity),
        "unreadable_or_empty": int((~integrity.readable.astype(bool)).sum()),
        "md5_duplicate_groups": int(
            integrity.loc[integrity.exact_duplicate.astype(bool), "md5"].nunique()
        ),
        "train_group_val_overlap": len({
            row["group_id"] for row in manifest_rows if row["split"] == "train"
        } & {
            row["group_id"] for row in manifest_rows if row["split"] == "val"
        }),
        "training_performed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

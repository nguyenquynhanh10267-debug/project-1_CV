"""Làm sạch bbox, chuẩn hóa tên file và gom ảnh có khả năng rò rỉ."""

from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from config import (
    ANNOTATIONS_PATH,
    DUPLICATE_GROUPS_PATH,
    IMAGE_METADATA_PATH,
    MIN_CROP_PX,
    OUT_DIR,
    PHASH_HAMMING_MAX,
    RAW_DIR,
    SEED,
    SUPPORTED_IMAGE_EXTENSIONS,
    TEMPORAL_GAP_MAX,
    TEMPORAL_HAMMING_MAX,
    ensure_inputs,
    filename_from_old_path,
    parse_args,
    seed_everything,
    markdown_table,
    setup_logging,
)

LOGGER = setup_logging("01_clean_and_group")
NUMERIC_STEM = re.compile(r"(\d+)")


class UnionFind:
    """Cấu trúc union-find để nối các frame có liên quan."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first: int, second: int) -> None:
        root_a, root_b = self.find(first), self.find(second)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def phash_hex(image: np.ndarray) -> str:
    """Tính pHash 64-bit bằng DCT OpenCV, không cần gói imagehash."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    median = np.median(low[1:])
    value = 0
    for bit in low > median:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming_distance(first: str, second: str) -> int | None:
    try:
        return (int(first, 16) ^ int(second, 16)).bit_count()
    except (TypeError, ValueError):
        return None


def sequence_number(filename: str) -> int | None:
    match = NUMERIC_STEM.search(Path(filename).stem)
    return int(match.group(1)) if match else None


def image_inventory() -> pd.DataFrame:
    """Lập danh sách ảnh từ raw/images; Stage 1 chỉ cung cấp metadata."""
    metadata = pd.read_csv(IMAGE_METADATA_PATH, encoding="utf-8-sig")
    if "filename" in metadata:
        metadata["filename"] = metadata["filename"].map(filename_from_old_path)
    else:
        metadata["filename"] = metadata["image_path"].map(filename_from_old_path)
    metadata_by_name = {
        row["filename"].lower(): row for row in metadata.to_dict("records")
    }

    paths = sorted(
        path for path in (RAW_DIR / "images").rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    records = []
    image_read_errors = []
    for path in tqdm(paths, desc="Kiểm tra ảnh đầu vào"):
        filename = path.name
        previous = metadata_by_name.get(filename.lower(), {})
        try:
            record = {
                "filename": filename,
                "split_original": str(previous.get("split", "unknown")),
                "phash": str(previous.get("phash", "")),
                "width": int(previous.get("width", 0) or 0),
                "height": int(previous.get("height", 0) or 0),
            }
            if not record["phash"] or record["phash"].lower() == "nan":
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("cv2.imread trả về None")
                record["phash"] = phash_hex(image)
                record["height"], record["width"] = image.shape[:2]
            records.append(record)
        except Exception as exc:
            image_read_errors.append({"filename": filename, "error": str(exc)})
            LOGGER.exception("Bỏ qua ảnh lỗi khi tạo inventory: %s", filename)
    if image_read_errors:
        pd.DataFrame(image_read_errors).to_csv(
            OUT_DIR / "image_inventory_errors.csv", index=False, encoding="utf-8-sig"
        )
    else:
        (OUT_DIR / "image_inventory_errors.csv").unlink(missing_ok=True)
    return pd.DataFrame(records)


def clean_annotations(inventory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    source = pd.read_csv(ANNOTATIONS_PATH, encoding="utf-8-sig")
    source["filename"] = source["image_path"].map(filename_from_old_path)
    inventory_by_name = inventory.set_index(inventory["filename"].str.lower())
    fixed_rows = []
    fixes = []
    dropped = []

    for row in tqdm(source.to_dict("records"), desc="Làm sạch bounding box"):
        filename = row["filename"]
        image_info = inventory_by_name.loc[filename.lower()] if filename.lower() in inventory_by_name.index else None
        if image_info is None or isinstance(image_info, pd.DataFrame):
            dropped.append({"filename": filename, "reason": "Không tìm thấy ảnh duy nhất tương ứng"})
            continue
        try:
            width = int(image_info["width"])
            height = int(image_info["height"])
            values = [float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")]
            if width <= 0 or height <= 0 or not np.isfinite(values).all():
                raise ValueError("Kích thước ảnh hoặc tọa độ bbox không hợp lệ")
            before = dict(zip(("xmin", "ymin", "xmax", "ymax"), values))
            after = {
                "xmin": float(np.clip(values[0], 0, width)),
                "ymin": float(np.clip(values[1], 0, height)),
                "xmax": float(np.clip(values[2], 0, width)),
                "ymax": float(np.clip(values[3], 0, height)),
            }
            overflow = {
                "left": max(0.0, -values[0]),
                "top": max(0.0, -values[1]),
                "right": max(0.0, values[2] - width),
                "bottom": max(0.0, values[3] - height),
            }
            if before != after:
                fixes.append({
                    "filename": filename,
                    "class_id": int(row["class_id"]),
                    "before": json.dumps(before, ensure_ascii=False),
                    "after": json.dumps(after, ensure_ascii=False),
                    "overflow_px": json.dumps(overflow, ensure_ascii=False),
                    "max_overflow_px": max(overflow.values()),
                })
            bbox_width = after["xmax"] - after["xmin"]
            bbox_height = after["ymax"] - after["ymin"]
            if bbox_width <= 0 or bbox_height <= 0:
                dropped.append({"filename": filename, "reason": "BBox rỗng sau khi clip"})
                continue
            fixed_rows.append({
                "filename": filename,
                "split_original": str(image_info["split_original"]),
                "class_id": int(row["class_id"]),
                "class_name": str(row.get("class_name", "")),
                **after,
                "img_w": width,
                "img_h": height,
                "bbox_w": bbox_width,
                "bbox_h": bbox_height,
                "is_tiny": min(bbox_width, bbox_height) < MIN_CROP_PX,
            })
        except Exception as exc:
            dropped.append({"filename": filename, "reason": str(exc)})
            LOGGER.exception("Không thể làm sạch bbox trong %s", filename)
    return pd.DataFrame(fixed_rows), pd.DataFrame(fixes), dropped


def build_groups(inventory: pd.DataFrame) -> pd.DataFrame:
    ordered = inventory.sort_values("filename", key=lambda col: col.str.lower()).reset_index(drop=True)
    union_find = UnionFind(len(ordered))
    name_to_index = {name.lower(): index for index, name in enumerate(ordered["filename"])}

    # Dùng các nhóm trùng đã được xác định ở Stage 1 làm gợi ý bổ sung.
    if DUPLICATE_GROUPS_PATH.exists():
        try:
            duplicate_frame = pd.read_csv(DUPLICATE_GROUPS_PATH, encoding="utf-8-sig")
            required = {"group_id", "image_path"}
            if required.issubset(duplicate_frame.columns):
                for _, group in duplicate_frame.groupby("group_id"):
                    indices = [
                        name_to_index[name.lower()]
                        for name in group["image_path"].map(filename_from_old_path)
                        if name.lower() in name_to_index
                    ]
                    for index in indices[1:]:
                        union_find.union(indices[0], index)
        except Exception:
            LOGGER.exception("Không dùng được duplicate_groups.csv; tiếp tục với pHash.")

    hashes = [str(value) for value in ordered["phash"]]
    for first in tqdm(range(len(ordered)), desc="Gom ảnh gần trùng pHash"):
        for second in range(first + 1, len(ordered)):
            distance = hamming_distance(hashes[first], hashes[second])
            if distance is not None and distance <= PHASH_HAMMING_MAX:
                union_find.union(first, second)

    numbered = [
        (sequence_number(row.filename), index, row.phash)
        for index, row in enumerate(ordered.itertuples(index=False))
    ]
    numbered.sort(key=lambda item: (item[0] is None, item[0] or 0, item[1]))
    for position, (number, index, image_hash) in enumerate(numbered):
        if number is None:
            continue
        for other_number, other_index, other_hash in numbered[position + 1:]:
            if other_number is None:
                continue
            gap = other_number - number
            if gap > TEMPORAL_GAP_MAX:
                break
            if gap >= 0:
                distance = hamming_distance(str(image_hash), str(other_hash))
                if distance is not None and distance <= TEMPORAL_HAMMING_MAX:
                    union_find.union(index, other_index)

    members: dict[int, list[int]] = {}
    for index in range(len(ordered)):
        members.setdefault(union_find.find(index), []).append(index)
    sorted_groups = sorted(
        members.values(),
        key=lambda indices: min(ordered.loc[indices, "filename"].str.lower()),
    )
    group_ids = {}
    group_sizes = {}
    for group_number, indices in enumerate(sorted_groups, start=1):
        group_id = f"group_{group_number:05d}"
        for index in indices:
            group_ids[index] = group_id
            group_sizes[index] = len(indices)
    ordered["group_id"] = [group_ids[index] for index in range(len(ordered))]
    ordered["group_size"] = [group_sizes[index] for index in range(len(ordered))]
    return ordered[["filename", "group_id", "group_size", "split_original", "phash", "width", "height"]]


def write_report(
    fixed: pd.DataFrame,
    fixes: pd.DataFrame,
    groups: pd.DataFrame,
    dropped: list[dict],
) -> None:
    group_sizes = groups.groupby("group_id").size().sort_values(ascending=False)
    largest_fraction = float(group_sizes.iloc[0] / len(groups)) if len(groups) else 0.0
    if largest_fraction > 0.10:
        LOGGER.warning(
            "Nhóm lớn nhất chiếm %.1f%% ảnh; cân nhắc giảm TEMPORAL_HAMMING_MAX hoặc PHASH_HAMMING_MAX.",
            largest_fraction * 100,
        )
    fixed.to_csv(OUT_DIR / "annotations_fixed.csv", index=False, encoding="utf-8-sig")
    fixes.to_csv(OUT_DIR / "bbox_fixes.csv", index=False, encoding="utf-8-sig")
    groups.drop(columns=["phash", "width", "height"]).to_csv(
        OUT_DIR / "image_groups.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(dropped, columns=["filename", "reason"]).to_csv(
        OUT_DIR / "dropped_annotations.csv", index=False, encoding="utf-8-sig"
    )

    report_lines = [
        "# Báo cáo làm sạch và gom nhóm",
        "",
        f"- Ảnh trong inventory: **{len(groups):,}**",
        f"- Bbox còn lại sau làm sạch: **{len(fixed):,}**",
        f"- Bbox đã clip: **{len(fixes):,}**",
        f"- Bbox bị loại: **{len(dropped):,}**",
        f"- Ảnh không có bbox được giữ làm nền: **{len(groups) - fixed['filename'].nunique():,}**",
        f"- Số nhóm độc lập: **{groups['group_id'].nunique():,}**",
        f"- Nhóm lớn nhất: **{int(group_sizes.iloc[0]) if len(group_sizes) else 0} ảnh ({largest_fraction:.1%})**",
        "",
        "## Phân bố kích thước nhóm (ảnh)",
        "",
        markdown_table(group_sizes.describe().round(2).rename_axis("stat").reset_index()),
        "",
        "## Mẫu bbox bị clip",
        "",
        markdown_table(fixes.head(20), index=False) if not fixes.empty else "Không có bbox cần sửa.",
        "",
        "## Ghi chú",
        "",
        f"- Ngưỡng pHash: Hamming <= {PHASH_HAMMING_MAX}.",
        f"- Ngưỡng liên tiếp theo tên file: gap <= {TEMPORAL_GAP_MAX}, Hamming <= {TEMPORAL_HAMMING_MAX}.",
        "- Bbox có cạnh nhỏ hơn MIN_CROP_PX được giữ cho detection và đánh dấu `is_tiny=True`.",
    ]
    (OUT_DIR / "cleaning_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    LOGGER.info(
        "Hoàn tất clean/group: %d ảnh, %d bbox, %d group, %d bbox sửa, %d bbox bỏ.",
        len(groups), len(fixed), groups["group_id"].nunique(), len(fixes), len(dropped),
    )


def main() -> None:
    args = parse_args("Làm sạch bbox và tạo nhóm ảnh chống rò rỉ.")
    seed_everything(SEED)
    ensure_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inventory = image_inventory()
    fixed, fixes, dropped = clean_annotations(inventory)
    groups = build_groups(inventory)
    write_report(fixed, fixes, groups, dropped)


if __name__ == "__main__":
    main()

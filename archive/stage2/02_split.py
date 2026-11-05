"""Chia train/val/test theo group, không tách các frame liên quan."""

from __future__ import annotations

import json
import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold

from config import (
    CLASS_NAMES_PATH,
    N_SEED_TRIALS,
    OUT_DIR,
    RARE_CLASS_THRESHOLD,
    SEED,
    SPLIT_RATIOS,
    ensure_inputs,
    markdown_table,
    parse_args,
    read_class_names,
    seed_everything,
    setup_logging,
)

LOGGER = setup_logging("02_split")
SPLITS = ("train", "val", "test")


def build_image_labels(
    groups: pd.DataFrame,
    annotations: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, int]]:
    global_bbox_counts = annotations.groupby("class_id").size().to_dict()
    by_image = annotations.groupby("filename")["class_id"].apply(list).to_dict()
    labels = []
    for row in groups.itertuples(index=False):
        image_classes = by_image.get(row.filename, [])
        if image_classes:
            label = min(
                image_classes,
                key=lambda class_id: (global_bbox_counts.get(int(class_id), 0), int(class_id)),
            )
        else:
            label = -1
        labels.append(label)
    result = groups.copy()
    result["stratify_label"] = labels
    result["n_bbox"] = result["filename"].map(annotations.groupby("filename").size()).fillna(0).astype(int)
    return result, global_bbox_counts


def candidate_split(frame: pd.DataFrame, seed: int) -> dict[str, set[int]]:
    """Tạo một lần split lồng nhau: outer test, inner validation."""
    x = np.zeros((len(frame), 1), dtype=np.uint8)
    y = frame["stratify_label"].to_numpy()
    groups = frame["group_id"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(outer.split(x, y, groups))
    remaining = frame.iloc[train_val_idx].reset_index()
    x_inner = np.zeros((len(remaining), 1), dtype=np.uint8)
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + 10_007)
    train_idx, val_idx = next(
        inner.split(
            x_inner,
            remaining["stratify_label"].to_numpy(),
            remaining["group_id"].to_numpy(),
        )
    )
    original_indices = remaining["index"].to_numpy()
    return {
        "train": set(original_indices[train_idx].tolist()),
        "val": set(original_indices[val_idx].tolist()),
        "test": set(frame.index[test_idx].tolist()),
    }


def score_candidate(
    frame: pd.DataFrame,
    annotations: pd.DataFrame,
    assignment: dict[str, set[int]],
) -> tuple[int, int, float, float]:
    split_by_index = {
        index: split for split, indices in assignment.items() for index in indices
    }
    image_counts = {
        split: sum(split_by_index.get(index) == split for index in range(len(frame)))
        for split in SPLITS
    }
    total_images = max(len(frame), 1)
    ratio_error = sum(
        abs(image_counts[split] / total_images - ratio)
        for split, ratio in zip(SPLITS, SPLIT_RATIOS)
    )

    frame_split = frame.copy()
    frame_split["split"] = [split_by_index.get(index, "missing") for index in range(len(frame))]
    joined = annotations.merge(frame_split[["filename", "split"]], on="filename", how="left")
    all_classes = sorted(annotations["class_id"].astype(int).unique().tolist())
    missing_train = sum(
        not ((joined["class_id"] == class_id) & (joined["split"] == "train")).any()
        for class_id in all_classes
    )
    missing_validation_test = sum(
        not ((joined["class_id"] == class_id) & (joined["split"] == split)).any()
        for class_id in all_classes
        for split in ("val", "test")
    )
    global_distribution = annotations["class_id"].value_counts(normalize=True)
    class_distribution_error = 0.0
    for split in SPLITS:
        split_rows = joined[joined["split"] == split]
        if split_rows.empty:
            class_distribution_error += 1.0
            continue
        distribution = split_rows["class_id"].value_counts(normalize=True)
        class_distribution_error += float(
            sum(abs(distribution.get(class_id, 0.0) - global_distribution.get(class_id, 0.0))
                for class_id in all_classes) / max(len(all_classes), 1)
        )
    return missing_train, missing_validation_test, ratio_error, class_distribution_error


def original_cross_split_groups(groups: pd.DataFrame) -> int:
    known = groups[groups["split_original"].isin(SPLITS)]
    return int(
        known.groupby("group_id")["split_original"].nunique().gt(1).sum()
    )


def create_report(
    manifest: pd.DataFrame,
    annotations: pd.DataFrame,
    image_count_by_class: pd.Series,
    original_leakage: int,
    selected_seed: int,
    score: tuple[int, float, float],
) -> None:
    names = read_class_names(CLASS_NAMES_PATH)
    annotations_with_split = annotations.merge(
        manifest[["filename", "split"]], on="filename", how="left"
    )
    rows = []
    for class_id in sorted(set(annotations["class_id"].astype(int)) | set(range(len(names)))):
        class_rows = annotations_with_split[annotations_with_split["class_id"] == class_id]
        result = {
            "class_id": class_id,
            "class_name": names[class_id] if class_id < len(names) else f"class_{class_id}",
            "image_count": int(image_count_by_class.get(class_id, 0)),
            "is_rare": int(image_count_by_class.get(class_id, 0)) < RARE_CLASS_THRESHOLD,
        }
        for split in SPLITS:
            subset = class_rows[class_rows["split"] == split]
            result[f"{split}_images"] = int(subset["filename"].nunique())
            result[f"{split}_bboxes"] = int(len(subset))
        result["missing_val_or_test"] = not (
            result["val_bboxes"] > 0 and result["test_bboxes"] > 0
        )
        rows.append(result)
    class_split = pd.DataFrame(rows)
    class_split.to_csv(OUT_DIR / "class_split_stats.csv", index=False, encoding="utf-8-sig")

    totals = manifest.groupby("split").agg(
        image_count=("filename", "nunique"), group_count=("group_id", "nunique")
    ).reindex(SPLITS, fill_value=0)
    bbox_totals = annotations.merge(manifest[["filename", "split"]], on="filename")
    bbox_counts = bbox_totals.groupby("split").size().reindex(SPLITS, fill_value=0)

    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    plot_data = class_split.set_index("class_name")[
        ["train_images", "val_images", "test_images"]
    ]
    proportions = plot_data.div(plot_data.sum(axis=1).replace(0, 1), axis=0)
    ax = proportions.plot(
        kind="bar", stacked=True, figsize=(18, 7),
        color=["#4c78a8", "#f2cf5b", "#e45756"],
    )
    ax.set_title("Tỉ lệ train/validation/test theo lớp")
    ax.set_xlabel("Lớp biển báo")
    ax.set_ylabel("Tỉ lệ ảnh")
    ax.legend(["Train", "Validation", "Test"], title="Tập dữ liệu")
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "split_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    report_lines = [
        "# Báo cáo chia tập dữ liệu",
        "",
        f"- Seed được chọn: **{selected_seed}** (SEED={SEED}, {N_SEED_TRIALS} lần thử).",
        f"- Điểm `(cặp lớp-split thiếu train, cặp lớp-split thiếu val/test, "
        f"lệch tỉ lệ, lệch phân bố lớp)`: `{score}`.",
        "",
        "## Quy mô split",
        "",
        markdown_table(totals, index=True),
        "",
        "| Split | Số bbox | Tỉ lệ ảnh |",
        "|---|---:|---:|",
    ]
    for split, ratio in zip(SPLITS, SPLIT_RATIOS):
        report_lines.append(
            f"| {split} | {int(bbox_counts[split])} | "
            f"{totals.loc[split, 'image_count'] / max(len(manifest), 1):.1%} "
            f"(mục tiêu {ratio:.0%}) |"
        )
    report_lines.extend([
        "",
        "## Phân bố bbox theo lớp và split",
        "",
        markdown_table(class_split, index=False),
        "",
        "Lớp được xem là hiếm nếu số ảnh chứa lớp nhỏ hơn "
        f"{RARE_CLASS_THRESHOLD}. Cột `missing_val_or_test` đánh dấu lớp không có bbox "
        "ở validation hoặc test.",
        "",
        "## Rò rỉ giữa split",
        "",
        f"- Nhóm vắt qua nhiều split trong split gốc: **{original_leakage}**.",
        "- Nhóm vắt qua nhiều split sau khi chia theo group: **0**.",
        "",
        "Ảnh nền được gán nhãn phân tầng riêng. `split_original` chỉ dùng để đối chiếu, "
        "không được dùng làm nhãn huấn luyện hoặc đánh giá.",
    ])
    (OUT_DIR / "split_report.md").write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    args = parse_args("Chia dữ liệu train/val/test theo group.")
    seed_everything(SEED)
    ensure_inputs()
    groups = pd.read_csv(OUT_DIR / "image_groups.csv", encoding="utf-8-sig")
    annotations = pd.read_csv(OUT_DIR / "annotations_fixed.csv", encoding="utf-8-sig")
    frame, _ = build_image_labels(groups, annotations)
    image_count_by_class = annotations.groupby("class_id")["filename"].nunique()
    overall_classes = set(annotations["class_id"].astype(int).unique())

    best: tuple[tuple[int, int, float, float], int, dict[str, set[int]]] | None = None
    for trial in range(N_SEED_TRIALS):
        seed = SEED + trial
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="The least populated class in y has only .* members",
                    category=UserWarning,
                )
                assignment = candidate_split(frame, seed)
            score = score_candidate(frame, annotations, assignment)
            candidate = (score, seed, assignment)
            if best is None or candidate[0] < best[0]:
                best = candidate
        except Exception:
            LOGGER.exception("Lần chia với seed=%d không thành công.", seed)
    if best is None:
        raise RuntimeError("Không tạo được split hợp lệ trong các lần thử.")

    if best[0][0] != 0:
        raise RuntimeError(
            "Không tìm được seed có đủ mọi lớp trong train. "
            "Một số lớp có thể chỉ xuất hiện trong một group; cần kiểm tra group/đổi chiến lược."
        )
    score, selected_seed, assignment = best
    frame["split"] = ""
    for split, indices in assignment.items():
        frame.loc[list(indices), "split"] = split
    train_classes = set(
        annotations.merge(frame[["filename", "split"]], on="filename")
        .query("split == 'train'")["class_id"].astype(int)
    )
    missing_train = overall_classes - train_classes
    if missing_train:
        raise AssertionError(f"Có lớp không xuất hiện ở train: {sorted(missing_train)}")

    group_split_counts = frame.groupby("group_id")["split"].nunique()
    if group_split_counts.gt(1).any():
        raise AssertionError("Có group_id xuất hiện ở nhiều split.")

    manifest = frame[
        ["filename", "group_id", "split", "n_bbox", "split_original"]
    ].sort_values("filename")
    manifest.to_csv(OUT_DIR / "split_manifest.csv", index=False, encoding="utf-8-sig")
    original_leakage = original_cross_split_groups(groups)
    (OUT_DIR / "selected_split_seed.json").write_text(
        json.dumps(
            {"seed": selected_seed, "score": score, "configured_seed": SEED},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    create_report(
        manifest, annotations, image_count_by_class,
        original_leakage, selected_seed, score,
    )
    LOGGER.info(
        "Split hoàn tất với seed=%d, score=%s, ảnh=%s, nhóm rò rỉ gốc=%d.",
        selected_seed, score, manifest["split"].value_counts().to_dict(), original_leakage,
    )


if __name__ == "__main__":
    main()

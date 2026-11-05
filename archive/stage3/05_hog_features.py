"""Quét cấu hình HOG trên train/val và xuất đặc trưng cho Giai đoạn 4."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from skimage.feature import hog
from tqdm.auto import tqdm

from config import (
    FIGURES_DIR, HOG_DIR, OUTPUT_DIR, PROCESSED_DIR, SEED,
    guard_split_access, load_final_test_inputs, load_inputs,
    parse_args, select_train_val, setup_logging,
)
from cv_ops import hog_extract

LOGGER = setup_logging("05_hog_features")
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _read_default_config():
    path = PROCESSED_DIR / "classification" / "64" / "hog_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu cấu hình HOG Stage 2: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    return {
        "size": 64,
        "orientations": int(config["orientations"]),
        "pixels_per_cell": [int(v) for v in config["pixels_per_cell"]],
        "cells_per_block": [int(v) for v in config["cells_per_block"]],
        "block_norm": config.get("block_norm", "L2-Hys"),
        "input_type": "gray",
    }


def _add_size(frame):
    result = frame.copy()
    result["size"] = result["crop_path"].map(
        lambda value: int(Path(str(value).replace("\\", "/")).parents[2].name)
        if Path(str(value).replace("\\", "/")).parents[2].name.isdigit() else 0
    )
    return result[result["size"].isin([64, 128])]


def _vector(image, size, orientations, cell, block, input_type):
    resized = cv2.resize(
        image, (size, size),
        interpolation=cv2.INTER_AREA if image.shape[0] > size else cv2.INTER_CUBIC,
    )
    config = {
        "orientations": orientations,
        "pixels_per_cell": [cell, cell],
        "cells_per_block": [block, block],
        "block_norm": "L2-Hys",
        "input_type": input_type,
    }
    return hog_extract(resized, config)


def _cached_images(manifest, cache, errors):
    images, kept_rows = [], []
    for row in manifest.itertuples(index=False):
        path = str(row.crop_path)
        if path not in cache:
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                errors.append({"crop_path": path, "error": "Không đọc được crop"})
                continue
            cache[path] = image
        images.append(cache[path])
        kept_rows.append(row._asdict())
    return pd.DataFrame(kept_rows), images


def _build_sweep(crops, selected, default_config):
    image_cache, errors, results = {}, [], []
    selected_train = set(selected.loc[selected["split"] == "train", "filename"])
    selected_val = set(selected.loc[selected["split"] == "val", "filename"])
    train_base = _add_size(crops[(crops["split"] == "train") & crops["source_image"].isin(selected_train)])
    val_base = _add_size(crops[(crops["split"] == "val") & crops["source_image"].isin(selected_val)])
    grid = list(itertools.product(
        (64, 128), (6, 9, 12), (4, 8, 16), (2, 3),
        ("gray", "v", "gray_hsv"),
    ))
    for size, orient, cell, block, input_type in tqdm(grid, desc="Quét cấu hình HOG"):
        key = (size, orient, cell, block, input_type)
        train_manifest, train_images = _cached_images(
            train_base[train_base["size"] == size], image_cache, errors
        )
        val_manifest, val_images = _cached_images(
            val_base[val_base["size"] == size], image_cache, errors
        )
        if train_manifest.empty or val_manifest.empty:
            continue
        start = time.perf_counter()
        try:
            train_x = np.stack([_vector(image, size, orient, cell, block, input_type) for image in train_images])
            val_x = np.stack([_vector(image, size, orient, cell, block, input_type) for image in val_images])
        except Exception as exc:
            LOGGER.warning("Không trích được HOG config=%s: %s", key, exc)
            continue
        extraction_ms = (time.perf_counter() - start) * 1000 / max(len(train_images) + len(val_images), 1)
        train_y = train_manifest["class_id"].astype(int).to_numpy()
        val_y = val_manifest["class_id"].astype(int).to_numpy()
        for c_value in (0.1, 1.0, 10.0):
            start = time.perf_counter()
            try:
                model = LinearSVC(C=c_value, class_weight="balanced", random_state=SEED, max_iter=5000)
                model.fit(train_x, train_y)
                predicted = model.predict(val_x)
                train_ms = (time.perf_counter() - start) * 1000
                results.append({
                    "size": size, "orientations": orient, "pixels_per_cell": cell,
                    "cells_per_block": block, "input_type": input_type, "C": c_value,
                    "accuracy": accuracy_score(val_y, predicted),
                    "macro_f1": f1_score(val_y, predicted, average="macro", zero_division=0),
                    "feature_dim": train_x.shape[1],
                    "feature_ms_per_crop": extraction_ms, "train_ms": train_ms,
                    "config_key": "|".join(map(str, key)),
                })
            except Exception as exc:
                LOGGER.warning("LinearSVC lỗi config=%s C=%s: %s", key, c_value, exc)
    return pd.DataFrame(results), image_cache, errors


def _group_cv(config, c_value, manifest, image_cache, errors):
    size, orient, cell, block, input_type = config
    subset = manifest[manifest["size"] == size].reset_index(drop=True)
    subset, images = _cached_images(subset, image_cache, errors)
    if subset.empty:
        return np.nan, np.nan, 0
    X = np.stack([_vector(image, size, orient, cell, block, input_type) for image in images])
    y = subset["class_id"].astype(int).to_numpy()
    groups = subset["group_id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups), start=1):
        try:
            model = LinearSVC(C=c_value, class_weight="balanced", random_state=SEED, max_iter=5000)
            model.fit(X[train_idx], y[train_idx])
            scores.append(f1_score(y[val_idx], model.predict(X[val_idx]), average="macro", zero_division=0))
        except Exception as exc:
            LOGGER.warning("Bỏ fold %d Group CV do lớp hiếm: %s", fold, exc)
    return (float(np.mean(scores)), float(np.std(scores)), len(scores)) if scores else (np.nan, np.nan, 0)


def _make_hog_grid(train_manifest, image_cache):
    from config import DATASET_DIR

    codes = (DATASET_DIR / "raw" / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    selected, family_remaining = [], {"W": 2, "P": 2, "R": 2, "I": 2}
    for row in train_manifest.itertuples(index=False):
        class_id = int(row.class_id)
        code = codes[class_id] if class_id < len(codes) else "?"
        family = code.split(".", 1)[0].split("*", 1)[0]
        if family not in family_remaining or family_remaining[family] <= 0:
            continue
        image = image_cache.get(str(row.crop_path))
        if image is None:
            image = cv2.imread(str(row.crop_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, visualization = hog(
            gray, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), visualize=True, feature_vector=True,
        )
        selected.append((image, visualization, f"{class_id:02d} {code}"))
        family_remaining[family] -= 1
        if len(selected) >= 8:
            break
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 2, figsize=(7, max(4, 2.2 * len(selected))))
    if len(selected) == 1:
        axes = np.array([axes])
    for axis, (image, visualization, title) in zip(axes, selected):
        axis[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis[0].set_title(title)
        axis[1].imshow(visualization, cmap="gray")
        axis[1].set_title("Biểu diễn HOG")
        axis[0].axis("off")
        axis[1].axis("off")
    fig.suptitle("Trực quan HOG trên các họ biển tiêu biểu")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hog_visualization.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _export_split(name, manifest, config):
    size, orient, cell, block, input_type = config
    cache, errors = {}, []
    clean_manifest, images = _cached_images(manifest.reset_index(drop=True), cache, errors)
    vectors = np.stack([_vector(image, size, orient, cell, block, input_type) for image in images]) if images else np.empty((0, 0), dtype=np.float32)
    labels = clean_manifest["class_id"].astype(int).to_numpy()
    if "is_aug" not in clean_manifest.columns:
        clean_manifest["is_aug"] = False
    clean_manifest.to_csv(
        HOG_DIR / f"manifest_{name}.csv", index=False, encoding="utf-8-sig"
    )
    np.save(HOG_DIR / f"X_{name}.npy", vectors)
    np.save(HOG_DIR / f"y_{name}.npy", labels)
    if len(vectors) != len(clean_manifest):
        raise AssertionError(f"Vector/manifest lệch: {name}")
    return clean_manifest, vectors, errors


def main() -> None:
    args = parse_args(__doc__ or "Trích xuất đặc trưng HOG.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    HOG_DIR.mkdir(parents=True, exist_ok=True)
    split, _, crops, _, _, _ = load_inputs()
    selected = select_train_val(split, args.max_images)
    default_config = _read_default_config()
    sweep, image_cache, errors = _build_sweep(crops, selected, default_config)
    if sweep.empty:
        raise RuntimeError("Không có cấu hình HOG nào chạy thành công.")
    sweep.to_csv(OUTPUT_DIR / "hog_sweep.csv", index=False, encoding="utf-8-sig")

    default_mask = (
        (sweep["size"] == default_config["size"])
        & (sweep["orientations"] == default_config["orientations"])
        & (sweep["pixels_per_cell"] == default_config["pixels_per_cell"][0])
        & (sweep["cells_per_block"] == default_config["cells_per_block"][0])
        & (sweep["input_type"] == "gray")
    )
    default_row = sweep[default_mask].sort_values("macro_f1", ascending=False).iloc[0]
    top_configs = sweep.sort_values("macro_f1", ascending=False).drop_duplicates("config_key").head(3)
    if default_row["config_key"] not in set(top_configs["config_key"]):
        top_configs = pd.concat([top_configs, sweep[sweep["config_key"] == default_row["config_key"]].nlargest(1, "macro_f1")])

    selected_train = set(selected.loc[selected["split"] == "train", "filename"])
    selected_val = set(selected.loc[selected["split"] == "val", "filename"])
    train_all = _add_size(crops[(crops["split"] == "train") & crops["source_image"].isin(selected_train)])
    val_all = _add_size(crops[(crops["split"] == "val") & crops["source_image"].isin(selected_val)])
    combined = pd.concat([train_all, val_all], ignore_index=True)
    cv_errors = []
    cv_records = []
    for row in tqdm(top_configs.itertuples(index=False), total=len(top_configs), desc="Group CV top-3"):
        config_key = (
            int(row.size), int(row.orientations), int(row.pixels_per_cell),
            int(row.cells_per_block), row.input_type,
        )
        mean_score, std_score, folds = _group_cv(
            config_key, float(row.C), combined, image_cache, cv_errors
        )
        cv_records.append({
            "config_key": row.config_key, "C": row.C,
            "cv_macro_f1_mean": mean_score, "cv_macro_f1_std": std_score,
            "n_valid_folds": folds,
        })
    cv_frame = pd.DataFrame(cv_records)
    cv_frame.to_csv(OUTPUT_DIR / "hog_top3_group_cv.csv", index=False, encoding="utf-8-sig")
    default_cv = cv_frame[cv_frame["config_key"] == default_row["config_key"]]
    best_cv_row = cv_frame.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]
    if not default_cv.empty and pd.notna(best_cv_row["cv_macro_f1_mean"]):
        improve = float(best_cv_row["cv_macro_f1_mean"] - default_cv.iloc[0]["cv_macro_f1_mean"])
    else:
        improve = float("nan")
    if pd.notna(improve) and improve > 0.01:
        chosen = top_configs[top_configs["config_key"] == best_cv_row["config_key"]].iloc[0]
        decision = f"Thay mặc định: Group CV macro-F1 cải thiện {improve:.4f} (>0.01)."
    else:
        chosen = default_row
        decision = "Giữ cấu hình HOG mặc định: top-3 không chứng minh cải thiện Group CV >0.01."
    chosen_config = (
        int(chosen["size"]), int(chosen["orientations"]),
        int(chosen["pixels_per_cell"]), int(chosen["cells_per_block"]),
        chosen["input_type"],
    )
    final_config = {
        "size": chosen_config[0], "orientations": chosen_config[1],
        "pixels_per_cell": [chosen_config[2], chosen_config[2]],
        "cells_per_block": [chosen_config[3], chosen_config[3]],
        "block_norm": "L2-Hys", "input_type": chosen_config[4],
        "C": float(chosen["C"]), "validation_macro_f1": float(chosen["macro_f1"]),
        "group_cv_improvement_over_default": improve, "decision_vi": decision,
    }
    (HOG_DIR / "hog_config_final.json").write_text(
        json.dumps(final_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_manifest = train_all[train_all["size"] == chosen_config[0]].reset_index(drop=True)
    val_manifest = val_all[val_all["size"] == chosen_config[0]].reset_index(drop=True)
    train_manifest, train_x, train_errors = _export_split("train", train_manifest, chosen_config)
    val_manifest, val_x, val_errors = _export_split("val", val_manifest, chosen_config)
    errors.extend(train_errors + val_errors + cv_errors)

    aug_path = PROCESSED_DIR / "classification_aug" / str(chosen_config[0]) / "manifest.csv"
    if aug_path.is_file():
        aug = pd.read_csv(aug_path, encoding="utf-8-sig")
        aug["is_aug"] = aug["is_aug"].astype(str).str.lower().isin(["true", "1", "yes"])
        aug = aug[
            (aug["split"] == "train")
            & aug["source_image"].isin(selected_train)
        ].copy()
        aug, aug_x, aug_errors = _export_split("train_aug", aug, chosen_config)
        errors.extend(aug_errors)
    else:
        np.save(HOG_DIR / "X_train_aug.npy", np.empty((0, 0), dtype=np.float32))
        np.save(HOG_DIR / "y_train_aug.npy", np.empty((0,), dtype=np.int64))
        pd.DataFrame(columns=["crop_path", "class_id", "source_image", "group_id", "is_aug"]).to_csv(
            HOG_DIR / "manifest_train_aug.csv", index=False, encoding="utf-8-sig"
        )

    # Fit lại cấu hình đã chọn trên train sạch, đánh giá confusion chỉ trên val.
    model = LinearSVC(C=float(chosen["C"]), class_weight="balanced", random_state=SEED, max_iter=5000)
    model.fit(train_x, train_manifest["class_id"].astype(int).to_numpy())
    val_y = val_manifest["class_id"].astype(int).to_numpy()
    val_pred = model.predict(val_x)
    labels = sorted(set(val_y.tolist()) | set(val_pred.tolist()))
    matrix = confusion_matrix(val_y, val_pred, labels=labels)
    confusion_rows = []
    for i, true_id in enumerate(labels):
        for j, pred_id in enumerate(labels):
            if i != j and matrix[i, j] > 0:
                confusion_rows.append({
                    "true_class_id": true_id, "pred_class_id": pred_id,
                    "count": int(matrix[i, j]),
                })
    confusion_frame = pd.DataFrame(confusion_rows, columns=["true_class_id", "pred_class_id", "count"])
    confusion_frame.sort_values("count", ascending=False).head(15).to_csv(
        OUTPUT_DIR / "hog_top_confusions.csv", index=False, encoding="utf-8-sig"
    )
    target_pairs = {
        tuple(sorted(pair)) for pair in ((1, 37), (15, 21), (6, 50), (7, 32))
    }
    target_pairs.update(
        tuple(sorted(pair))
        for pair in itertools.combinations((38, 39, 40, 41), 2)
    )
    family_confusions = confusion_frame[
        confusion_frame.apply(
            lambda row: tuple(sorted((int(row["true_class_id"]), int(row["pred_class_id"]))))
            in target_pairs,
            axis=1,
        )
    ].copy()
    family_confusions.to_csv(
        OUTPUT_DIR / "hog_targeted_confusions.csv", index=False, encoding="utf-8-sig"
    )
    _make_hog_grid(train_manifest, image_cache)

    # Chỉ lấy crop test sau khi sweep, Group CV và cấu hình cuối đã được cố định.
    if args.final:
        guard_split_access("test", True, LOGGER)
        _, _, test_crops, _ = load_final_test_inputs(args.final, LOGGER)
        test_manifest = _add_size(test_crops)
        test_manifest = test_manifest[test_manifest["size"] == chosen_config[0]].reset_index(drop=True)
        _export_split("test", test_manifest, chosen_config)
    else:
        for path in (HOG_DIR / "X_test.npy", HOG_DIR / "y_test.npy", HOG_DIR / "manifest_test.csv"):
            path.unlink(missing_ok=True)
    if errors:
        pd.DataFrame(errors).to_csv(OUTPUT_DIR / "hog_errors.csv", index=False, encoding="utf-8-sig")
    else:
        (OUTPUT_DIR / "hog_errors.csv").unlink(missing_ok=True)
    LOGGER.info(
        "HOG hoàn tất: train=%d, val=%d, macro-F1 val=%.4f, config=%s; test %s.",
        len(train_manifest), len(val_manifest), float(chosen["macro_f1"]),
        final_config, "được xuất cuối" if args.final else "không được truy cập",
    )


if __name__ == "__main__":
    main()

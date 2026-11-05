"""Đánh giá các biến thể tiền xử lý trên validation bằng HOG + LinearSVC."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

from config import OUT_DIR, SEED, parse_args, seed_everything, setup_logging

LOGGER = setup_logging("06_ablation_preprocess")
CLASSIFICATION_DIR = OUT_DIR / "classification" / "64"
VARIANTS = (
    "Không xử lý",
    "CLAHE kênh L",
    "Gaussian Blur",
    "Histogram Equalization",
    "CLAHE + Gaussian Blur",
)


def preprocess(image: np.ndarray, variant: str) -> np.ndarray:
    if variant in ("CLAHE kênh L", "CLAHE + Gaussian Blur"):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = cv2.cvtColor(
            cv2.merge((clahe.apply(lightness), channel_a, channel_b)),
            cv2.COLOR_LAB2BGR,
        )
    if variant == "Gaussian Blur" or variant == "CLAHE + Gaussian Blur":
        image = cv2.GaussianBlur(image, (3, 3), 0)
    if variant == "Histogram Equalization":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        image = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    return image


def hog_feature(image: np.ndarray) -> np.ndarray:
    from skimage.feature import hog

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def load_split(manifest: pd.DataFrame, split: str) -> tuple[list[np.ndarray], np.ndarray]:
    subset = manifest[manifest["split"] == split]
    images, labels = [], []
    for row in tqdm(subset.itertuples(index=False), total=len(subset), desc=f"Đọc crop {split}"):
        try:
            image = cv2.imread(row.crop_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Không đọc được ảnh crop")
            images.append(image)
            labels.append(int(row.class_id))
        except Exception:
            LOGGER.exception("Bỏ qua crop lỗi: %s", row.crop_path)
    return images, np.asarray(labels, dtype=np.int64)


def main() -> None:
    parse_args("Ablation tiền xử lý HOG + LinearSVC.")
    seed_everything(SEED)
    manifest_path = OUT_DIR / "classification_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Chưa có manifest classification: {manifest_path}")
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    manifest = manifest[
        manifest["crop_path"].map(lambda path: Path(path).parents[2].name == "64")
    ]
    train_images, y_train = load_split(manifest, "train")
    val_images, y_val = load_split(manifest, "val")
    if not train_images or not val_images:
        raise RuntimeError("Cần có crop ở cả train và validation để chạy ablation.")
    all_labels = np.unique(np.concatenate([y_train, y_val]))
    rows = []

    for variant in VARIANTS:
        extraction_start = time.perf_counter()
        train_features = np.asarray(
            [hog_feature(preprocess(image.copy(), variant)) for image in tqdm(
                train_images, desc=f"HOG train — {variant}"
            )],
            dtype=np.float32,
        )
        val_features = np.asarray(
            [hog_feature(preprocess(image.copy(), variant)) for image in tqdm(
                val_images, desc=f"HOG val — {variant}"
            )],
            dtype=np.float32,
        )
        extraction_seconds = time.perf_counter() - extraction_start

        model = LinearSVC(
            class_weight="balanced",
            random_state=SEED,
            max_iter=5000,
            dual="auto",
        )
        train_start = time.perf_counter()
        model.fit(train_features, y_train)
        training_seconds = time.perf_counter() - train_start
        predictions = model.predict(val_features)
        rows.append({
            "variant": variant,
            "accuracy": accuracy_score(y_val, predictions),
            "macro_f1": f1_score(
                y_val, predictions, labels=all_labels,
                average="macro", zero_division=0,
            ),
            "hog_extraction_seconds": extraction_seconds,
            "training_seconds": training_seconds,
            "train_samples": len(y_train),
            "val_samples": len(y_val),
        })

    results = pd.DataFrame(rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    )
    results.to_csv(
        OUT_DIR / "ablation_results.csv", index=False, encoding="utf-8-sig"
    )
    plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axis = plt.subplots(figsize=(11, 6))
    plot_data = results.set_index("variant")[["accuracy", "macro_f1"]]
    plot_data.plot(kind="bar", ax=axis, color=["#4c78a8", "#f58518"])
    axis.set_title("So sánh tiền xử lý bằng HOG + LinearSVC trên validation")
    axis.set_xlabel("Biến thể tiền xử lý")
    axis.set_ylabel("Điểm số")
    axis.legend(["Accuracy", "Macro-F1"])
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_preprocess.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    best = results.iloc[0]
    baseline = results[results["variant"] == "Không xử lý"].iloc[0]
    difference = best["macro_f1"] - baseline["macro_f1"]
    recommendation = (
        f"Biến thể đạt Macro-F1 cao nhất trên validation là **{best['variant']}** "
        f"(Macro-F1={best['macro_f1']:.4f}, Accuracy={best['accuracy']:.4f}). "
        f"So với không xử lý, Macro-F1 thay đổi {difference:+.4f}. "
        "Chỉ nên đưa biến thể này vào pipeline chính thức nếu lợi ích lặp lại được "
        "trên nhiều seed và test set độc lập; nếu chênh lệch nhỏ, giữ ảnh gốc để tránh "
        "làm mất chi tiết/đổi phân bố màu."
    )
    (OUT_DIR / "ablation_conclusion.md").write_text(
        "# Kết luận ablation\n\n" + recommendation + "\n",
        encoding="utf-8",
    )
    print(recommendation)
    LOGGER.info("Ablation hoàn tất. Khuyến nghị: %s", best["variant"])


if __name__ == "__main__":
    main()

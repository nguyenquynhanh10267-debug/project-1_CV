"""Combine color-based candidate generation with the versioned SVM classifier."""

from __future__ import annotations

from typing import Any

import numpy as np

from image_processing import find_candidates

from .svm_classifier import SVMClassifier


class SVMDetector:
    """Generate candidate boxes and classify their image crops."""

    def __init__(
        self,
        classifier: SVMClassifier | None = None,
        *,
        generator_options: dict[str, Any] | None = None,
    ) -> None:
        self.classifier = classifier or SVMClassifier()
        self.generator_options = dict(generator_options or {})

    def detect(
        self,
        image: np.ndarray,
        thresholds: dict[str, Any],
        *,
        include_background: bool = False,
    ) -> list[dict[str, Any]]:
        """Return candidate boxes with SVM labels and non-probabilistic scores."""
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        if not thresholds:
            raise ValueError("Cần truyền HSV thresholds đã được chọn/đọc từ cấu hình.")

        candidates = find_candidates(
            image,
            thresholds,
            **self.generator_options,
        )
        crops: list[np.ndarray] = []
        for candidate in candidates:
            x, y = int(candidate["x"]), int(candidate["y"])
            width, height = int(candidate["w"]), int(candidate["h"])
            crop = image[y:y + height, x:x + width]
            if crop.size == 0:
                raise ValueError(f"Candidate tạo crop rỗng: {candidate}")
            crops.append(crop)

        predictions = self.classifier.predict_batch(crops)
        detections = []
        for candidate, prediction in zip(candidates, predictions, strict=True):
            if prediction.is_background and not include_background:
                continue
            detections.append({
                **candidate,
                "class_id": prediction.class_id,
                "class_name": prediction.class_name,
                "decision_score": prediction.decision_score,
                "is_background": prediction.is_background,
            })
        return detections

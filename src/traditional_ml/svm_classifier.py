"""Load a versioned SVM artifact and classify BGR image crops."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .preprocessing import preprocess_for_svm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "svm" / "clean_v1" / "classifier_balanced"


@dataclass(frozen=True)
class SVMPrediction:
    class_id: int
    class_name: str
    decision_score: float | None
    is_background: bool


class SVMClassifier:
    """Classify image crops using the preprocessing settings saved with a model."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        model_path = self.model_dir / "svm_model.joblib"
        mapping_path = self.model_dir / "class_mapping.json"
        config_path = self.model_dir / "preprocessing_config.json"
        required = (model_path, mapping_path, config_path)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Thiếu artifact SVM:\n" + "\n".join(missing))

        self.model = joblib.load(model_path)
        self.preprocessing_config = self._read_json(config_path)
        mapping = self._read_json(mapping_path)
        self.class_names = self._load_class_names(mapping)
        self.background_class_id = self._load_background_id(mapping)
        self.preprocessing = self._validate_preprocessing(self.preprocessing_config)
        model_classes = {int(class_id) for class_id in self.model.classes_}
        if not model_classes.issubset(self.class_names):
            unknown = sorted(model_classes - self.class_names.keys())
            raise ValueError(f"Model chứa class ID không có trong mapping: {unknown}")
        if self.model.n_features_in_ != self._expected_feature_count():
            raise ValueError(
                "Số feature của model không khớp preprocessing: "
                f"{self.model.n_features_in_} != {self._expected_feature_count()}"
            )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"JSON phải chứa object: {path}")
        return value

    @staticmethod
    def _load_class_names(mapping: dict[str, Any]) -> dict[int, str]:
        classes = mapping.get("classes")
        if not isinstance(classes, list) or not classes:
            raise ValueError("class_mapping.json phải có danh sách classes không rỗng.")
        result: dict[int, str] = {}
        for item in classes:
            if not isinstance(item, dict) or "class_id" not in item:
                raise ValueError("Mỗi class mapping phải có class_id.")
            class_id = int(item["class_id"])
            name = item.get("name_en") or item.get("name_vi")
            if not isinstance(name, str) or not name:
                raise ValueError(f"Thiếu tên class cho class_id={class_id}.")
            if class_id in result:
                raise ValueError(f"class_id bị lặp trong mapping: {class_id}")
            result[class_id] = name
        background = mapping.get("background")
        if isinstance(background, dict) and "class_id" in background:
            background_id = int(background["class_id"])
            if background_id in result:
                raise ValueError(f"Background class ID trùng class mapping: {background_id}")
            result[background_id] = str(
                background.get("name_en") or background.get("name_vi") or "Background"
            )
        return result

    @staticmethod
    def _load_background_id(mapping: dict[str, Any]) -> int | None:
        background = mapping.get("background")
        if background is None:
            return None
        if not isinstance(background, dict) or "class_id" not in background:
            raise ValueError("background trong class_mapping.json không hợp lệ.")
        return int(background["class_id"])

    @staticmethod
    def _validate_preprocessing(config: dict[str, Any]) -> dict[str, Any]:
        size = config.get("size")
        mode = config.get("mode")
        if not isinstance(size, int) or size <= 0:
            raise ValueError("preprocessing_config.json cần size nguyên dương.")
        if mode not in {"gray", "rgb"}:
            raise ValueError("preprocessing_config.json mode phải là gray hoặc rgb.")
        return {
            "size": size,
            "mode": mode,
            "blur": bool(config.get("blur", False)),
            "clahe": bool(config.get("clahe", False)),
        }

    def _expected_feature_count(self) -> int:
        channels = 3 if self.preprocessing["mode"] == "rgb" else 1
        return self.preprocessing["size"] ** 2 * channels

    def predict_batch(self, crops: list[np.ndarray]) -> list[SVMPrediction]:
        """Predict labels for BGR crops and retain SVM decision scores."""
        if not crops:
            return []
        features = np.stack([
            preprocess_for_svm(
                crop,
                size=self.preprocessing["size"],
                mode=self.preprocessing["mode"],
                blur=self.preprocessing["blur"],
                clahe=self.preprocessing["clahe"],
            )
            for crop in crops
        ])
        predicted_ids = self.model.predict(features)
        raw_scores = self.model.decision_function(features)
        scores = np.asarray(raw_scores)

        predictions: list[SVMPrediction] = []
        model_classes = [int(value) for value in self.model.classes_]
        for index, predicted_id_value in enumerate(predicted_ids):
            predicted_id = int(predicted_id_value)
            if predicted_id not in self.class_names:
                raise ValueError(f"Model trả về class ID chưa map: {predicted_id}")
            if scores.ndim == 1 and len(model_classes) == 2:
                score = float(scores[index])
                if predicted_id == model_classes[0]:
                    score = -score
            elif scores.ndim == 2 and scores.shape[1] == len(model_classes):
                score = float(scores[index, model_classes.index(predicted_id)])
            else:
                raise ValueError(
                    "Không thể ánh xạ decision_function sang class ID: "
                    f"shape={scores.shape}, classes={len(model_classes)}"
                )
            predictions.append(SVMPrediction(
                class_id=predicted_id,
                class_name=self.class_names[predicted_id],
                decision_score=score,
                is_background=predicted_id == self.background_class_id,
            ))
        return predictions

    def predict(self, crop: np.ndarray) -> SVMPrediction:
        """Predict one BGR crop."""
        return self.predict_batch([crop])[0]

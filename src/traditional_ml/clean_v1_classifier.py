"""Public load/predict helpers for the clean_v1 52-class SVM model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .svm_classifier import SVMClassifier, SVMPrediction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "classical_cv"
    / "clean_v1"
    / "classifier_svm"
)


def load_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> SVMClassifier:
    """Load the clean_v1 model bundle for reuse in a detector or API."""
    return SVMClassifier(model_dir=model_dir)


def predict(crop: np.ndarray, model: SVMClassifier) -> SVMPrediction:
    """Predict one OpenCV BGR crop with a previously loaded model."""
    return model.predict(crop)

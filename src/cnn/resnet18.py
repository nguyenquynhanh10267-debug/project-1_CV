"""Pretrained ResNet18 architecture and inference wrapper for Vietnamese traffic signs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from .dataset import IMAGENET_MEAN, IMAGENET_STD, preprocess_crop_for_cnn
from .model import CNNPrediction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESNET18_MODEL_DIR = PROJECT_ROOT / "models" / "resnet18" / "clean_v1"
RESNET18_IMAGE_SIZE = 96


def build_resnet18(
    num_classes: int = 52,
    *,
    pretrained: bool = True,
    dropout: float = 0.25,
) -> nn.Module:
    """Create a ResNet18 model adapted to 52-class traffic sign classification."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


class ResNet18Classifier:
    """Load a saved ResNet18 bundle and classify OpenCV BGR crops."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_RESNET18_MODEL_DIR,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        weights_path = self.model_dir / "best.pt"
        mapping_path = self.model_dir / "class_mapping.json"
        config_path = self.model_dir / "preprocessing_config.json"

        missing = [str(p) for p in (weights_path, mapping_path, config_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError("Thiếu artifact ResNet18:\n" + "\n".join(missing))

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.preprocessing_config = json.loads(config_path.read_text(encoding="utf-8"))
        self.image_size = int(self.preprocessing_config.get("size", RESNET18_IMAGE_SIZE))
        mean_cfg = self.preprocessing_config.get("mean", list(IMAGENET_MEAN))
        std_cfg = self.preprocessing_config.get("std", list(IMAGENET_STD))
        self.mean = (float(mean_cfg[0]), float(mean_cfg[1]), float(mean_cfg[2]))
        self.std = (float(std_cfg[0]), float(std_cfg[1]), float(std_cfg[2]))

        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        classes = mapping.get("classes", [])
        self.class_names = {
            int(item["class_id"]): str(item.get("name_vi") or item.get("name_en"))
            for item in classes
        }

        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        num_classes = int(checkpoint.get("num_classes", len(self.class_names)))
        self.model = build_resnet18(num_classes=num_classes, pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_batch(self, crops: list[np.ndarray]) -> list[CNNPrediction]:
        """Classify a list of BGR crops and return predicted class + softmax confidence."""
        if not crops:
            return []
        batch = torch.stack([
            preprocess_crop_for_cnn(crop, self.image_size, self.mean, self.std)
            for crop in crops
        ]).to(self.device)
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=1)
        confidences, pred_ids = torch.max(probs, dim=1)
        top_logits = logits.gather(1, pred_ids.unsqueeze(1)).squeeze(1)

        results: list[CNNPrediction] = []
        for idx in range(len(crops)):
            cid = int(pred_ids[idx].item())
            results.append(
                CNNPrediction(
                    class_id=cid,
                    class_name=self.class_names[cid],
                    confidence=float(confidences[idx].item()),
                    logit_score=float(top_logits[idx].item()),
                )
            )
        return results

    def predict(self, crop: np.ndarray) -> CNNPrediction:
        """Classify one OpenCV BGR crop."""
        return self.predict_batch([crop])[0]


def load_resnet18_model(
    model_dir: str | Path = DEFAULT_RESNET18_MODEL_DIR,
    device: str | torch.device | None = None,
) -> ResNet18Classifier:
    """Convenience loader for the clean_v1 ResNet18 bundle."""
    return ResNet18Classifier(model_dir=model_dir, device=device)

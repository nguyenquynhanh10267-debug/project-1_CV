"""Custom CNN architecture and inference wrapper for Vietnamese traffic signs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .dataset import CNN_IMAGE_SIZE, preprocess_crop_for_cnn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CNN_MODEL_DIR = PROJECT_ROOT / "models" / "cnn" / "clean_v1"


@dataclass(frozen=True)
class CNNPrediction:
    class_id: int
    class_name: str
    confidence: float
    logit_score: float


class _ConvBlock(nn.Module):
    """Two-layer convolutional block with BatchNorm and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        double_conv: bool = True,
        pool: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if double_conv:
            layers.extend([
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TrafficSignCNN(nn.Module):
    """Compact 4-stage CNN designed for 64x64 traffic sign crop classification."""

    def __init__(self, num_classes: int = 52, dropout: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            _ConvBlock(3, 32, double_conv=False, pool=True),      # 64 -> 32
            _ConvBlock(32, 64, double_conv=False, pool=True),     # 32 -> 16
            _ConvBlock(64, 128, double_conv=True, pool=True),     # 16 -> 8
            _ConvBlock(128, 256, double_conv=False, pool=False),  # 8 -> 8
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.65),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class CNNClassifier:
    """Load a saved TrafficSignCNN bundle and classify OpenCV BGR crops."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_CNN_MODEL_DIR,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        weights_path = self.model_dir / "best.pt"
        mapping_path = self.model_dir / "class_mapping.json"
        config_path = self.model_dir / "preprocessing_config.json"

        missing = [str(p) for p in (weights_path, mapping_path, config_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError("Thiếu artifact CNN:\n" + "\n".join(missing))

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.preprocessing_config = json.loads(config_path.read_text(encoding="utf-8"))
        self.image_size = int(self.preprocessing_config.get("size", CNN_IMAGE_SIZE))

        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        self.class_names = self._load_class_names(mapping)

        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        num_classes = int(checkpoint.get("num_classes", len(self.class_names)))
        self.model = TrafficSignCNN(num_classes=num_classes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _load_class_names(mapping: dict[str, Any]) -> dict[int, str]:
        classes = mapping.get("classes")
        if not isinstance(classes, list) or not classes:
            raise ValueError("class_mapping.json thiếu danh sách classes.")
        return {
            int(item["class_id"]): str(item.get("name_vi") or item.get("name_en"))
            for item in classes
        }

    @torch.inference_mode()
    def predict_batch(self, crops: list[np.ndarray]) -> list[CNNPrediction]:
        """Classify a list of BGR crops and return predicted class + softmax confidence."""
        if not crops:
            return []
        batch = torch.stack(
            [preprocess_crop_for_cnn(crop, self.image_size) for crop in crops]
        ).to(self.device)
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


def load_cnn_model(
    model_dir: str | Path = DEFAULT_CNN_MODEL_DIR,
    device: str | torch.device | None = None,
) -> CNNClassifier:
    """Convenience loader matching traditional_ml.clean_v1_classifier.load_model."""
    return CNNClassifier(model_dir=model_dir, device=device)

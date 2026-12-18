"""Dataset loading and preprocessing transforms for clean_v1 CNN crops."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CNN_IMAGE_SIZE = 64
CNN_MEAN = (0.5, 0.5, 0.5)
CNN_STD = (0.5, 0.5, 0.5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    image_size: int = CNN_IMAGE_SIZE,
    mean: tuple[float, float, float] = CNN_MEAN,
    std: tuple[float, float, float] = CNN_STD,
) -> transforms.Compose:
    """Traffic-sign safe augmentation: no horizontal or vertical flip."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomAffine(
            degrees=10.0,
            translate=(0.06, 0.06),
            scale=(0.90, 1.10),
            shear=4.0,
        ),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.15,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_eval_transform(
    image_size: int = CNN_IMAGE_SIZE,
    mean: tuple[float, float, float] = CNN_MEAN,
    std: tuple[float, float, float] = CNN_STD,
) -> transforms.Compose:
    """Deterministic preprocessing transform for validation and inference."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def preprocess_crop_for_cnn(
    bgr_crop: np.ndarray,
    image_size: int = CNN_IMAGE_SIZE,
    mean: tuple[float, float, float] = CNN_MEAN,
    std: tuple[float, float, float] = CNN_STD,
) -> torch.Tensor:
    """Convert one OpenCV BGR crop into a normalized CHW float32 tensor."""
    if bgr_crop is None or bgr_crop.size == 0:
        raise ValueError("Crop đầu vào cho CNN bị rỗng.")
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
        interpolation = (
            cv2.INTER_AREA
            if rgb.shape[0] > image_size or rgb.shape[1] > image_size
            else cv2.INTER_LINEAR
        )
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=interpolation)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).to(dtype=torch.float32) / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


class TrafficSignCropDataset(Dataset):
    """PyTorch Dataset backed by verified clean_v1 crop paths and labels."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        labels: Sequence[int],
        transform: transforms.Compose | None = None,
        *,
        preload: bool = True,
    ) -> None:
        if len(image_paths) != len(labels):
            raise ValueError("Số lượng ảnh và nhãn không khớp.")
        self.image_paths = list(image_paths)
        self.labels = [int(label) for label in labels]
        self.transform = transform or build_eval_transform()
        self._cached_images: list[Image.Image] | None = None
        if preload:
            self._cached_images = []
            for path in self.image_paths:
                with Image.open(path) as img:
                    self._cached_images.append(img.convert("RGB"))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self._cached_images is not None:
            rgb = self._cached_images[index]
        else:
            with Image.open(self.image_paths[index]) as img:
                rgb = img.convert("RGB")
        return self.transform(rgb), self.labels[index]

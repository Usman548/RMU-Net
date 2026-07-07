from __future__ import annotations

import random
from typing import Callable

import numpy as np
import torch


class Augmentor:
    """Flip, rotation, and scale+crop augmentation (paper Section 3.2)."""

    def __init__(self, image_size: int = 224, p: float = 0.5) -> None:
        self.image_size = image_size
        self.p = p

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if random.random() < self.p:
            image = np.flip(image, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()
        if random.random() < self.p:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=0).copy()
        if random.random() < self.p:
            angle = random.choice([90, 180, 270])
            image = np.rot90(image, k=angle // 90, axes=(1, 2)).copy()
            mask = np.rot90(mask, k=angle // 90).copy()
        if random.random() < self.p:
            scale = random.uniform(0.85, 1.15)
            h, w = mask.shape
            new_h, new_w = int(h * scale), int(w * scale)
            image_scaled = self._resize_channels(image, new_h, new_w)
            mask_scaled = self._resize_mask(mask, new_h, new_w)
            image, mask = self._center_crop(image_scaled, mask_scaled)
        return image, mask

    def _resize_channels(self, image: np.ndarray, h: int, w: int) -> np.ndarray:
        from scipy.ndimage import zoom

        factors = (1.0, h / image.shape[1], w / image.shape[2])
        return zoom(image, factors, order=1)

    def _resize_mask(self, mask: np.ndarray, h: int, w: int) -> np.ndarray:
        from scipy.ndimage import zoom

        return zoom(mask, (h / mask.shape[0], w / mask.shape[1]), order=0)

    def _center_crop(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, h, w = image.shape
        top = max(0, (h - self.image_size) // 2)
        left = max(0, (w - self.image_size) // 2)
        image = image[:, top : top + self.image_size, left : left + self.image_size]
        mask = mask[top : top + self.image_size, left : left + self.image_size]
        if image.shape[-1] != self.image_size or image.shape[-2] != self.image_size:
            image = self._resize_channels(image, self.image_size, self.image_size)
            mask = self._resize_mask(mask, self.image_size, self.image_size)
        return image, mask


def normalize_modalities(image: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[0]):
        channel = image[c].astype(np.float32)
        low, high = np.percentile(channel, 1), np.percentile(channel, 99)
        if high > low:
            channel = np.clip(channel, low, high)
            channel = (channel - low) / (high - low)
        normalized[c] = channel
    return normalized


def to_tensor(image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(image).float(), torch.from_numpy(mask).long()

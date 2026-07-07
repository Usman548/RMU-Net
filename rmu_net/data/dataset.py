from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rmu_net.data.transforms import Augmentor, normalize_modalities, to_tensor


MODALITIES = ("flair", "t1", "t1ce", "t2")


def discover_brats_cases(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        return []
    cases = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    valid = []
    for case in cases:
        if any(list(case.glob(f"*_{mod}.nii*")) for mod in MODALITIES):
            valid.append(case)
    return valid


def load_case_modalities(case_dir: Path) -> tuple[np.ndarray, np.ndarray | None]:
    import nibabel as nib

    arrays = []
    for mod in MODALITIES:
        matches = sorted(case_dir.glob(f"*_{mod}.nii*"))
        if not matches:
            raise FileNotFoundError(f"Missing modality {mod} in {case_dir}")
        arrays.append(np.asarray(nib.load(str(matches[0])).dataobj, dtype=np.float32))

    seg_matches = sorted(case_dir.glob("*_seg.nii*"))
    seg = np.asarray(nib.load(str(seg_matches[0])).dataobj, dtype=np.int16) if seg_matches else None
    volume = np.stack(arrays, axis=0)
    return volume, seg


def remap_brats_labels(mask: np.ndarray) -> np.ndarray:
    """Map BraTS labels {0,1,2,4} to consecutive class indices {0,1,2,3}."""
    remapped = np.zeros_like(mask, dtype=np.int64)
    remapped[mask == 1] = 1
    remapped[mask == 2] = 2
    remapped[mask == 4] = 3
    return remapped


def extract_2d_slices(
    volume: np.ndarray,
    seg: np.ndarray | None,
    image_size: int = 224,
    only_tumor_slices: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    from scipy.ndimage import zoom

    slices: list[tuple[np.ndarray, np.ndarray]] = []
    depth = volume.shape[1]
    for z in range(depth):
        if seg is not None and only_tumor_slices and not np.any(seg[:, :, z]):
            continue
        image_slice = volume[:, z]
        mask_slice = seg[:, :, z] if seg is not None else np.zeros(image_slice.shape[1:], dtype=np.int64)

        resized = []
        for c in range(image_slice.shape[0]):
            resized.append(zoom(image_slice[c], (image_size / image_slice.shape[0], image_size / image_slice.shape[1]), order=1))
        image_2d = np.stack(resized, axis=0).astype(np.float32)
        mask_2d = zoom(
            mask_slice,
            (image_size / mask_slice.shape[0], image_size / mask_slice.shape[1]),
            order=0,
        ).astype(np.int64)
        slices.append((normalize_modalities(image_2d), remap_brats_labels(mask_2d)))
    return slices


def create_synthetic_brats_slice(seed: int, image_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image = rng.normal(0.2, 0.05, (4, image_size, image_size)).astype(np.float32)
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    center = image_size // 2 + rng.integers(-10, 10, size=2)
    dist = np.sqrt((yy - center[0]) ** 2 + (xx - center[1]) ** 2)

    mask = np.zeros((image_size, image_size), dtype=np.int64)
    mask[dist < 70] = 2
    mask[dist < 45] = 1
    mask[dist < 20] = 3  # enhancing tumor class index

    for c in range(4):
        image[c, dist < 70] += 0.15
        image[c, dist < 45] += 0.1
        image[c, dist < 20] += 0.25

    image = np.clip(image, 0, 1)
    return image, mask


class BraTSSliceDataset(Dataset):
    """2D axial slices from BraTS multi-modal volumes (paper uses 224x224 input)."""

    def __init__(
        self,
        data_dir: Path,
        image_size: int = 224,
        augment: bool = False,
        synthetic_samples: int = 0,
        case_dirs: list[Path] | None = None,
    ) -> None:
        self.image_size = image_size
        self.augmentor = Augmentor(image_size=image_size) if augment else None
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []

        if synthetic_samples > 0:
            for i in range(synthetic_samples):
                self.samples.append(create_synthetic_brats_slice(seed=i, image_size=image_size))
        else:
            cases = case_dirs if case_dirs is not None else discover_brats_cases(data_dir)
            for case in cases:
                volume, seg = load_case_modalities(case)
                self.samples.extend(extract_2d_slices(volume, seg, image_size=image_size))

        if not self.samples and synthetic_samples == 0:
            for i in range(32):
                self.samples.append(create_synthetic_brats_slice(seed=i, image_size=image_size))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.samples[idx]
        if self.augmentor is not None:
            image, mask = self.augmentor(image, mask)
        return to_tensor(image, mask)

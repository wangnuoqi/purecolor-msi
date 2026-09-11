from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio  # type: ignore


EPS = 1e-7


def trim_size_to_patch_multiple(height: int, width: int, patch_size: int) -> Tuple[int, int]:
    trimmed_height = height - (height % patch_size)
    trimmed_width = width - (width % patch_size)
    if trimmed_height <= 0 or trimmed_width <= 0:
        raise ValueError("Image size must be larger than patch_size in both dimensions.")
    return trimmed_height, trimmed_width


@dataclass(frozen=True)
class SamplePaths:
    sample_id: str
    rgb_path: Path
    ms_path: Path
    wp_path: Path


def _read_rgb16_png(path: str | Path) -> np.ndarray:
    rgb = iio.imread(path)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise RuntimeError(f"Expected RGB-like image with shape (H, W, C), got {rgb.shape} from {path}")
    if rgb.shape[2] > 3:
        rgb = rgb[..., :3]
    return rgb


def _minmax_normalize_image(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32, copy=False)
    valid_min = float(arr.min())
    valid_max = float(arr.max())
    denom = valid_max - valid_min
    if denom <= EPS:
        return np.zeros_like(arr, dtype=np.float32)
    arr = (arr - valid_min) / denom
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


class PureColorMSIColorConstancyDatasetRGB16MinMax(Dataset):
    def __init__(
        self,
        samples: Sequence[SamplePaths],
        patch_size: int = 32,
        augment: bool = False,
    ):
        self.samples = list(samples)
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]

        rgb = _minmax_normalize_image(_read_rgb16_png(sample.rgb_path))
        ms = np.load(sample.ms_path).astype(np.float32)
        wp = np.load(sample.wp_path).astype(np.float32)

        if ms.ndim != 3 or ms.shape[2] != 9:
            raise RuntimeError(f"Expected MSI array shape (H, W, 9), got {ms.shape} from {sample.ms_path}")
        if wp.shape != (3,):
            raise RuntimeError(f"Expected white point shape (3,), got {wp.shape} from {sample.wp_path}")

        height = min(rgb.shape[0], ms.shape[0])
        width = min(rgb.shape[1], ms.shape[1])
        height, width = trim_size_to_patch_multiple(height, width, self.patch_size)

        rgb = rgb[:height, :width]
        ms = ms[:height, :width]

        if self.augment:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(np.flip(rgb, axis=1))
                ms = np.ascontiguousarray(np.flip(ms, axis=1))
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(np.flip(rgb, axis=0))
                ms = np.ascontiguousarray(np.flip(ms, axis=0))

        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        ms_tensor = torch.from_numpy(ms).permute(2, 0, 1)
        wp_tensor = torch.from_numpy(wp)

        return {
            "rgb": rgb_tensor,
            "ms": ms_tensor,
            "white_point": wp_tensor,
            "sample_id": sample.sample_id,
        }

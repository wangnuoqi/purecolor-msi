from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import png
import torch
from torch.utils.data import Dataset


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


def collect_reference_sample_ids(reference_dir: str | Path) -> List[str]:
    reference_dir = Path(reference_dir)
    sample_ids = sorted(path.stem for path in reference_dir.rglob("*") if path.is_file())
    if not sample_ids:
        raise RuntimeError(f"No sample files found in reference directory: {reference_dir}")
    return sample_ids


def collect_sample_paths(
    rgb_dir: str | Path,
    ms_dir: str | Path,
    wp_dir: str | Path,
    allowed_sample_ids: Optional[Sequence[str]] = None,
) -> List[SamplePaths]:
    rgb_dir = Path(rgb_dir)
    ms_dir = Path(ms_dir)
    wp_dir = Path(wp_dir)

    rgb_map = {path.stem: path for path in sorted(rgb_dir.glob("*.png"))}
    ms_map = {path.stem: path for path in sorted(ms_dir.glob("*.npy"))}
    wp_map = {path.stem: path for path in sorted(wp_dir.glob("*.npy"))}

    common_ids = sorted(set(rgb_map) & set(ms_map) & set(wp_map))
    if allowed_sample_ids is not None:
        allowed_set = set(allowed_sample_ids)
        common_ids = [sample_id for sample_id in common_ids if sample_id in allowed_set]
    if not common_ids:
        raise RuntimeError(f"No matched samples found across {rgb_dir}, {ms_dir}, and {wp_dir}.")

    return [
        SamplePaths(
            sample_id=sample_id,
            rgb_path=rgb_map[sample_id],
            ms_path=ms_map[sample_id],
            wp_path=wp_map[sample_id],
        )
        for sample_id in common_ids
    ]


def read_rgb_png(path: Path) -> np.ndarray:
    reader = png.Reader(filename=str(path))
    width, height, rows, info = reader.asDirect()
    bit_depth = info["bitdepth"]
    planes = info["planes"]

    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit depth {bit_depth} for {path}")

    dtype = np.uint8 if bit_depth == 8 else np.uint16
    image = np.asarray(list(rows), dtype=dtype).reshape(height, width, planes)

    if info["greyscale"]:
        image = np.repeat(image[..., :1], 3, axis=2)
    elif planes in (3, 4):
        image = image[..., :3]
    else:
        raise ValueError(f"Unsupported PNG channel layout with {planes} planes for {path}")

    max_value = float((1 << bit_depth) - 1)
    return image.astype(np.float32) / max_value


class PureColorMSIColorConstancyDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SamplePaths],
        patch_size: int = 32,
        augment: bool = False,
        preserve_rgb_resolution: bool = False,
    ):
        self.samples = list(samples)
        self.patch_size = patch_size
        self.augment = augment
        self.preserve_rgb_resolution = preserve_rgb_resolution

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]

        rgb = read_rgb_png(sample.rgb_path)
        ms = np.load(sample.ms_path).astype(np.float32)
        wp = np.load(sample.wp_path).astype(np.float32)

        if ms.ndim != 3 or ms.shape[2] != 9:
            raise RuntimeError(f"Expected MSI array shape (H, W, 9), got {ms.shape} from {sample.ms_path}")
        if wp.shape != (3,):
            raise RuntimeError(f"Expected white point shape (3,), got {wp.shape} from {sample.wp_path}")

        height = min(rgb.shape[0], ms.shape[0])
        width = min(rgb.shape[1], ms.shape[1])
        if self.preserve_rgb_resolution:
            rgb = rgb[:height, :width]
            ms_height, ms_width = trim_size_to_patch_multiple(height, width, self.patch_size)
            ms = ms[:ms_height, :ms_width]
        else:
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


class PureColorMSIEPCCDatasetV13(PureColorMSIColorConstancyDataset):
    """Full-resolution MSI dataset for EPCC-style whole-image statistics."""

    def __getitem__(self, index: int):
        sample = self.samples[index]
        rgb = read_rgb_png(sample.rgb_path)
        ms = np.load(sample.ms_path).astype(np.float32)
        wp = np.load(sample.wp_path).astype(np.float32)

        if ms.ndim != 3 or ms.shape[2] != 9:
            raise RuntimeError(f"Expected MSI array shape (H, W, 9), got {ms.shape} from {sample.ms_path}")
        if wp.shape != (3,):
            raise RuntimeError(f"Expected white point shape (3,), got {wp.shape} from {sample.wp_path}")

        height = min(rgb.shape[0], ms.shape[0])
        width = min(rgb.shape[1], ms.shape[1])
        rgb = rgb[:height, :width]
        ms = ms[:height, :width]

        if self.augment:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(np.flip(rgb, axis=1))
                ms = np.ascontiguousarray(np.flip(ms, axis=1))
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(np.flip(rgb, axis=0))
                ms = np.ascontiguousarray(np.flip(ms, axis=0))

        return {
            "rgb": torch.from_numpy(rgb).permute(2, 0, 1),
            "ms": torch.from_numpy(ms).permute(2, 0, 1),
            "white_point": torch.from_numpy(wp),
            "sample_id": sample.sample_id,
        }

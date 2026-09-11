#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bilateral filter based on the bilateral grid approximation.

This script follows the structure of the MATLAB implementation in:
  /mnt/d/nuoqi/halo-free/Matlab code E/bilateralFilter.m

It supports:
  1. Standard bilateral filtering (`edge == data`)
  2. Joint / cross bilateral filtering with an external guidance image
  3. Single-image mode and batch directory mode

Examples:
  python bl_filter.py \
      --input /path/in.png \
      --output /path/out.png \
      --sigma_spatial 8 \
      --sigma_range 0.08

  python bl_filter.py \
      --input_dir /path/in_dir \
      --output_dir /path/out_dir \
      --sigma_spatial 12 \
      --sigma_range 0.05 \
      --sampling_spatial 12 \
      --sampling_range 0.05

  python bl_filter.py \
      --input /path/in.png \
      --edge /path/guide.png \
      --output /path/out.png \
      --sigma_spatial 8 \
      --sigma_range 0.1
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


DEFAULT_INPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/mix")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/mix_blf")


def _read_image(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[-1] >= 4:
        return img[..., :3]
    return img


def _write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, img)


def _normalize_image(img: np.ndarray) -> tuple[np.ndarray, float]:
    img_f = img.astype(np.float64, copy=False)
    if np.issubdtype(img.dtype, np.integer):
        scale = float(np.iinfo(img.dtype).max)
    else:
        max_value = float(np.nanmax(img_f)) if img_f.size else 1.0
        scale = 1.0 if max_value <= 1.5 else max_value
    if scale <= 0:
        scale = 1.0
    return img_f / scale, scale


def _restore_image(img: np.ndarray, ref_dtype: np.dtype, scale: float) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0) * scale
    if np.issubdtype(ref_dtype, np.integer):
        return np.rint(img).astype(ref_dtype)
    return img.astype(ref_dtype, copy=False)


def _to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float64, copy=False)
    rgb = img.astype(np.float64, copy=False)
    return 0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(np.floor(2.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x * x) / (sigma * sigma))
    kernel_sum = float(kernel.sum())
    if kernel_sum == 0:
        return np.array([1.0], dtype=np.float64)
    return kernel / kernel_sum


def _convolve_along_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    if kernel.size == 1:
        return arr.copy()
    radius = kernel.size // 2
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr, pad_width, mode="constant", constant_values=0.0)
    return np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="valid"), axis, padded)


def _gaussian_blur_3d(arr: np.ndarray, sigma_xy: float, sigma_z: float) -> np.ndarray:
    kernel_xy = _gaussian_kernel_1d(sigma_xy)
    kernel_z = _gaussian_kernel_1d(sigma_z)
    out = _convolve_along_axis(arr, kernel_xy, axis=0)
    out = _convolve_along_axis(out, kernel_xy, axis=1)
    out = _convolve_along_axis(out, kernel_z, axis=2)
    return out


def _trilinear_interpolate(volume: np.ndarray, y: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    z0 = np.floor(z).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, volume.shape[0] - 1)
    x1 = np.clip(x0 + 1, 0, volume.shape[1] - 1)
    z1 = np.clip(z0 + 1, 0, volume.shape[2] - 1)

    y0 = np.clip(y0, 0, volume.shape[0] - 1)
    x0 = np.clip(x0, 0, volume.shape[1] - 1)
    z0 = np.clip(z0, 0, volume.shape[2] - 1)

    yd = y - y0
    xd = x - x0
    zd = z - z0

    c000 = volume[y0, x0, z0]
    c001 = volume[y0, x0, z1]
    c010 = volume[y0, x1, z0]
    c011 = volume[y0, x1, z1]
    c100 = volume[y1, x0, z0]
    c101 = volume[y1, x0, z1]
    c110 = volume[y1, x1, z0]
    c111 = volume[y1, x1, z1]

    c00 = c000 * (1.0 - zd) + c001 * zd
    c01 = c010 * (1.0 - zd) + c011 * zd
    c10 = c100 * (1.0 - zd) + c101 * zd
    c11 = c110 * (1.0 - zd) + c111 * zd

    c0 = c00 * (1.0 - xd) + c01 * xd
    c1 = c10 * (1.0 - xd) + c11 * xd
    return c0 * (1.0 - yd) + c1 * yd


def bilateral_filter_gray(
    data: np.ndarray,
    sigma_spatial: float | None = None,
    sigma_range: float | None = None,
    edge: np.ndarray | None = None,
    edge_min: float | None = None,
    edge_max: float | None = None,
    sampling_spatial: float | None = None,
    sampling_range: float | None = None,
) -> np.ndarray:
    if data.ndim != 2:
        raise ValueError("data must be a grayscale image with shape [H, W]")

    data = data.astype(np.float64, copy=False)
    edge = data if edge is None else edge.astype(np.float64, copy=False)

    if edge.shape != data.shape:
        raise ValueError("data and edge must have the same shape")

    input_height, input_width = data.shape

    if edge_min is None:
        edge_min = float(np.nanmin(edge))
    if edge_max is None:
        edge_max = float(np.nanmax(edge))
    edge_delta = edge_max - edge_min
    if edge_delta <= 0:
        return np.nan_to_num(data, copy=True)

    if sigma_spatial is None:
        sigma_spatial = min(input_width, input_height) / 16.0
    if sigma_range is None:
        sigma_range = 0.1 * edge_delta
    if sampling_spatial is None:
        sampling_spatial = sigma_spatial
    if sampling_range is None:
        sampling_range = sigma_range

    if sigma_spatial <= 0 or sigma_range <= 0:
        raise ValueError("sigma_spatial and sigma_range must be positive")
    if sampling_spatial <= 0 or sampling_range <= 0:
        raise ValueError("sampling_spatial and sampling_range must be positive")

    derived_sigma_spatial = sigma_spatial / sampling_spatial
    derived_sigma_range = sigma_range / sampling_range

    padding_xy = int(np.floor(2.0 * derived_sigma_spatial) + 1)
    padding_z = int(np.floor(2.0 * derived_sigma_range) + 1)

    downsampled_width = int(np.floor((input_width - 1) / sampling_spatial) + 1 + 2 * padding_xy)
    downsampled_height = int(np.floor((input_height - 1) / sampling_spatial) + 1 + 2 * padding_xy)
    downsampled_depth = int(np.floor(edge_delta / sampling_range) + 1 + 2 * padding_z)

    grid_data = np.zeros((downsampled_height, downsampled_width, downsampled_depth), dtype=np.float64)
    grid_weights = np.zeros_like(grid_data)

    ii, jj = np.meshgrid(np.arange(input_height), np.arange(input_width), indexing="ij")
    di = np.rint(ii / sampling_spatial).astype(np.int64) + padding_xy
    dj = np.rint(jj / sampling_spatial).astype(np.int64) + padding_xy
    dz = np.rint((edge - edge_min) / sampling_range).astype(np.int64) + padding_z
    dz = np.clip(dz, 0, downsampled_depth - 1)

    valid = ~np.isnan(data)
    np.add.at(grid_data, (di[valid], dj[valid], dz[valid]), data[valid])
    np.add.at(grid_weights, (di[valid], dj[valid], dz[valid]), 1.0)

    blurred_grid_data = _gaussian_blur_3d(grid_data, derived_sigma_spatial, derived_sigma_range)
    blurred_grid_weights = _gaussian_blur_3d(grid_weights, derived_sigma_spatial, derived_sigma_range)

    normalized_blurred_grid = np.zeros_like(blurred_grid_data)
    nonzero = blurred_grid_weights > 0
    normalized_blurred_grid[nonzero] = blurred_grid_data[nonzero] / blurred_grid_weights[nonzero]

    di_f = ii / sampling_spatial + padding_xy
    dj_f = jj / sampling_spatial + padding_xy
    dz_f = (edge - edge_min) / sampling_range + padding_z
    dz_f = np.clip(dz_f, 0.0, downsampled_depth - 1.0)

    output = _trilinear_interpolate(normalized_blurred_grid, di_f, dj_f, dz_f)
    mask = np.isnan(output)
    output[mask] = data[mask]
    return output


def bilateral_filter_rgb(
    image: np.ndarray,
    sigma_spatial: float | None = None,
    sigma_range: float | None = None,
    edge: np.ndarray | None = None,
    edge_min: float | None = None,
    edge_max: float | None = None,
    sampling_spatial: float | None = None,
    sampling_range: float | None = None,
) -> np.ndarray:
    image_norm, scale = _normalize_image(image)
    if image_norm.ndim == 2:
        edge_gray = None if edge is None else _to_grayscale(_normalize_image(edge)[0])
        out = bilateral_filter_gray(
            image_norm,
            sigma_spatial=sigma_spatial,
            sigma_range=sigma_range,
            edge=edge_gray,
            edge_min=edge_min,
            edge_max=edge_max,
            sampling_spatial=sampling_spatial,
            sampling_range=sampling_range,
        )
        return _restore_image(out, image.dtype, scale)

    if image_norm.ndim != 3 or image_norm.shape[-1] != 3:
        raise ValueError("expected grayscale or RGB image")

    if edge is None:
        edge_gray = _to_grayscale(image_norm)
    else:
        edge_gray = _to_grayscale(_normalize_image(edge)[0])

    filtered_channels = []
    for c in range(3):
        channel_out = bilateral_filter_gray(
            image_norm[..., c],
            sigma_spatial=sigma_spatial,
            sigma_range=sigma_range,
            edge=edge_gray,
            edge_min=edge_min,
            edge_max=edge_max,
            sampling_spatial=sampling_spatial,
            sampling_range=sampling_range,
        )
        filtered_channels.append(channel_out)

    output = np.stack(filtered_channels, axis=-1)
    return _restore_image(output, image.dtype, scale)


def process_one(
    input_path: Path,
    output_path: Path,
    sigma_spatial: float | None,
    sigma_range: float | None,
    edge_path: Path | None,
    edge_min: float | None,
    edge_max: float | None,
    sampling_spatial: float | None,
    sampling_range: float | None,
) -> None:
    image = _read_image(input_path)
    edge = _read_image(edge_path) if edge_path is not None else None
    output = bilateral_filter_rgb(
        image,
        sigma_spatial=sigma_spatial,
        sigma_range=sigma_range,
        edge=edge,
        edge_min=edge_min,
        edge_max=edge_max,
        sampling_spatial=sampling_spatial,
        sampling_range=sampling_range,
    )
    _write_image(output_path, output)


def _resolve_edge_path(image_path: Path, input_dir: Path, edge_dir: Path | None) -> Path | None:
    if edge_dir is None:
        return None
    rel = image_path.relative_to(input_dir)
    edge_path = edge_dir / rel
    if not edge_path.exists():
        raise FileNotFoundError(f"Guidance image not found: {edge_path}")
    return edge_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilateral filter using the bilateral grid approximation.")
    parser.add_argument("--input", type=Path, default=None, help="Input image path.")
    parser.add_argument("--output", type=Path, default=None, help="Output image path.")
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=None,
        help=f"Input image directory. Defaults to {DEFAULT_INPUT_DIR} when no input is specified.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help=f"Output image directory. Defaults to {DEFAULT_OUTPUT_DIR} when no output is specified.",
    )
    parser.add_argument("--edge", type=Path, default=None, help="Optional guidance image path.")
    parser.add_argument("--edge_dir", type=Path, default=None, help="Optional guidance image directory.")
    parser.add_argument("--sigma_spatial", type=float, default=None, help="Spatial sigma in pixel units.")
    parser.add_argument("--sigma_range", type=float, default=None, help="Range sigma in normalized [0, 1] units.")
    parser.add_argument("--edge_min", type=float, default=None, help="Minimum guidance value.")
    parser.add_argument("--edge_max", type=float, default=None, help="Maximum guidance value.")
    parser.add_argument(
        "--sampling_spatial",
        type=float,
        default=None,
        help="Spatial grid sampling step. Defaults to sigma_spatial.",
    )
    parser.add_argument(
        "--sampling_range",
        type=float,
        default=None,
        help="Range grid sampling step. Defaults to sigma_range.",
    )
    args = parser.parse_args()

    if args.input is None and args.input_dir is None:
        # Default to the user-requested batch folder when no explicit input is provided.
        args.input_dir = DEFAULT_INPUT_DIR
        if args.output_dir is None:
            args.output_dir = DEFAULT_OUTPUT_DIR

    if args.input_dir is not None:
        if args.output_dir is None:
            raise ValueError("--output_dir is required when using --input_dir")
        if not args.input_dir.exists():
            raise FileNotFoundError(str(args.input_dir))
        if args.edge is not None:
            raise ValueError("--edge cannot be used with --input_dir; use --edge_dir instead")

        image_paths = sorted(
            [p for p in args.input_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
        )
        if not image_paths:
            raise RuntimeError(f"No images found in {args.input_dir}")

        for image_path in image_paths:
            rel = image_path.relative_to(args.input_dir)
            output_path = args.output_dir / rel
            edge_path = _resolve_edge_path(image_path, args.input_dir, args.edge_dir)
            process_one(
                image_path,
                output_path,
                sigma_spatial=args.sigma_spatial,
                sigma_range=args.sigma_range,
                edge_path=edge_path,
                edge_min=args.edge_min,
                edge_max=args.edge_max,
                sampling_spatial=args.sampling_spatial,
                sampling_range=args.sampling_range,
            )

        print("Processed:", len(image_paths))
        print("Output dir:", args.output_dir)
        return

    if args.input is None or args.output is None:
        raise ValueError("--input and --output are required for single image mode")
    if not args.input.exists():
        raise FileNotFoundError(str(args.input))
    if args.edge is not None and not args.edge.exists():
        raise FileNotFoundError(str(args.edge))

    process_one(
        args.input,
        args.output,
        sigma_spatial=args.sigma_spatial,
        sigma_range=args.sigma_range,
        edge_path=args.edge,
        edge_min=args.edge_min,
        edge_max=args.edge_max,
        sampling_spatial=args.sampling_spatial,
        sampling_range=args.sampling_range,
    )
    print("Saved:", args.output)


if __name__ == "__main__":
    main()

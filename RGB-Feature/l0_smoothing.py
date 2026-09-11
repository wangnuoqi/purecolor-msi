#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio

from feat_extract_v4 import IMG_SUFFIXES


def _read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = img[..., None]
    return img


def _normalize_image(img: np.ndarray) -> Tuple[np.ndarray, np.dtype, float]:
    if np.issubdtype(img.dtype, np.integer):
        max_value = float(np.iinfo(img.dtype).max)
        return img.astype(np.float64) / max_value, img.dtype, max_value

    img_f = img.astype(np.float64)
    max_value = float(img_f.max()) if img_f.size > 0 else 1.0
    if max_value > 1.0:
        return img_f / max_value, img.dtype, max_value
    return img_f, img.dtype, 1.0


def _restore_image(img: np.ndarray, out_dtype: np.dtype, scale: float) -> np.ndarray:
    clipped = np.clip(img, 0.0, 1.0)
    if np.issubdtype(out_dtype, np.integer):
        return np.clip(np.round(clipped * scale), 0, scale).astype(out_dtype)
    return (clipped * scale).astype(out_dtype)


def _psf2otf(psf: np.ndarray, out_shape: Tuple[int, int]) -> np.ndarray:
    pad = np.zeros(out_shape, dtype=np.float64)
    ph, pw = psf.shape
    pad[:ph, :pw] = psf
    pad = np.roll(pad, shift=(-ph // 2, -pw // 2), axis=(0, 1))
    return np.fft.fft2(pad)


def l0_smooth(
    img: np.ndarray,
    lamb: float = 0.02,
    kappa: float = 2.0,
    beta_max: float = 1e5,
) -> np.ndarray:
    if img.ndim == 2:
        work = img[..., None]
        squeeze = True
    else:
        work = img
        squeeze = False

    h, w, c = work.shape
    otf_fx = _psf2otf(np.array([[1.0, -1.0]], dtype=np.float64), (h, w))
    otf_fy = _psf2otf(np.array([[1.0], [-1.0]], dtype=np.float64), (h, w))
    denormin2 = np.abs(otf_fx) ** 2 + np.abs(otf_fy) ** 2
    normin1 = np.fft.fft2(work, axes=(0, 1))

    s = work.astype(np.float64, copy=True)
    beta = 2.0 * lamb

    while beta < beta_max:
        h_grad = np.concatenate((np.diff(s, axis=1), s[:, :1, :] - s[:, -1:, :]), axis=1)
        v_grad = np.concatenate((np.diff(s, axis=0), s[:1, :, :] - s[-1:, :, :]), axis=0)

        if c == 1:
            mask = (h_grad[..., 0] ** 2 + v_grad[..., 0] ** 2) < (lamb / beta)
            mask = mask[..., None]
        else:
            mask = np.sum(h_grad ** 2 + v_grad ** 2, axis=2, keepdims=True) < (lamb / beta)

        h_grad = np.where(mask, 0.0, h_grad)
        v_grad = np.where(mask, 0.0, v_grad)

        h_div = np.concatenate((h_grad[:, -1:, :] - h_grad[:, :1, :], -np.diff(h_grad, axis=1)), axis=1)
        v_div = np.concatenate((v_grad[-1:, :, :] - v_grad[:1, :, :], -np.diff(v_grad, axis=0)), axis=0)
        normin2 = h_div + v_div

        fs = (normin1 + beta * np.fft.fft2(normin2, axes=(0, 1))) / (1.0 + beta * denormin2)[..., None]
        s = np.real(np.fft.ifft2(fs, axes=(0, 1)))
        beta *= kappa

    if squeeze:
        return s[..., 0]
    return s


def _process_one_image(
    input_path: Path,
    output_path: Path,
    lamb: float,
    kappa: float,
    beta_max: float,
) -> None:
    img = _read_image_lossless(input_path)
    norm_img, orig_dtype, scale = _normalize_image(img)
    out = l0_smooth(norm_img, lamb=lamb, kappa=kappa, beta_max=beta_max)
    restored = _restore_image(out, orig_dtype, scale)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(output_path, restored)


def _default_output_dir(input_dir: Path) -> Path:
    return input_dir.parent / "testinput-l0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch L0 gradient minimization smoothing for an image directory.")
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test_input"),
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to a sibling directory named testinput-l0.",
    )
    parser.add_argument("--lambda_", type=float, default=0.02, help="Sparsity weight in the L0 smoothing objective.")
    parser.add_argument("--kappa", type=float, default=2.0, help="Continuation factor for beta.")
    parser.add_argument("--beta_max", type=float, default=1e5, help="Upper bound for beta in continuation.")
    parser.add_argument("--max_images", type=int, default=0, help="Only process the first N images when > 0.")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir if args.output_dir is not None else _default_output_dir(input_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if args.lambda_ <= 0.0:
        raise ValueError("--lambda_ must be > 0")
    if args.kappa <= 1.0:
        raise ValueError("--kappa must be > 1")
    if args.beta_max <= 0.0:
        raise ValueError("--beta_max must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")

    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_SUFFIXES)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    copied_aux = 0
    for path in sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() not in IMG_SUFFIXES):
        shutil.copy2(path, output_dir / path.name)
        copied_aux += 1

    total = len(image_paths)
    for idx, path in enumerate(image_paths, start=1):
        _process_one_image(
            input_path=path,
            output_path=output_dir / path.name,
            lamb=args.lambda_,
            kappa=args.kappa,
            beta_max=args.beta_max,
        )
        print(f"processed {idx}/{total}: {path.name}")

    print(f"[Done] wrote {total} smoothed images to {output_dir}")
    if copied_aux > 0:
        print(f"[Done] copied {copied_aux} auxiliary files to {output_dir}")


if __name__ == "__main__":
    main()

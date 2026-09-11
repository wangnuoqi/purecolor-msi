#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vector Median Filter (VMF) for RGB images.

Supports single image or batch folder (PNG). Uses PyTorch for GPU acceleration
when available; falls back to NumPy on CPU.

Examples:
  python vmf_filter.py --input /path/in.png --output /path/out.png --n 3

  python vmf_filter.py --input_dir /path/in_dir --output_dir /path/out_dir --n 3
"""
import argparse
from pathlib import Path

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


def _read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] >= 4:
        img = img[..., :3]
    return img


def _write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, img)


def vector_median_filter_numpy(img: np.ndarray, n: int) -> np.ndarray:
    if n < 1 or n % 2 == 0:
        raise ValueError("n must be a positive odd integer")

    img_f = img.astype(np.float64, copy=False)
    h, w, c = img_f.shape
    if c != 3:
        raise ValueError("expected 3-channel RGB image")

    pad = n // 2
    padded = np.pad(img_f, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(img_f)

    for y in range(h):
        y0 = y
        y1 = y + n
        for x in range(w):
            x0 = x
            x1 = x + n
            window = padded[y0:y1, x0:x1, :].reshape(-1, 3)
            diffs = window[:, None, :] - window[None, :, :]
            dists = np.sqrt(np.sum(diffs * diffs, axis=2))
            sums = np.sum(dists, axis=1)
            idx = int(np.argmin(sums))
            out[y, x, :] = window[idx]

    if np.issubdtype(img.dtype, np.integer):
        out = np.clip(out, 0, np.iinfo(img.dtype).max)
        return out.astype(img.dtype)
    return out.astype(img.dtype, copy=False)


def vector_median_filter_torch(img: np.ndarray, n: int, device: str = "cuda", chunk: int = 4096) -> np.ndarray:
    if n < 1 or n % 2 == 0:
        raise ValueError("n must be a positive odd integer")

    import torch
    import torch.nn.functional as F

    img_f = img.astype(np.float32, copy=False)
    h, w, c = img_f.shape
    if c != 3:
        raise ValueError("expected 3-channel RGB image")

    x = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)  # 1x3xHxW
    x = x.to(device)

    pad = n // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")

    # Unfold to patches: 1 x (3*n*n) x (H*W)
    patches = F.unfold(x_pad, kernel_size=n)  # 1 x (3*n*n) x (H*W)
    patches = patches.squeeze(0).transpose(0, 1)  # (H*W) x (3*n*n)

    m = n * n
    patches = patches.view(-1, 3, m).transpose(1, 2).contiguous()  # (H*W) x m x 3

    total = patches.shape[0]
    out = torch.empty((total, 3), device=device, dtype=patches.dtype)

    # Process in chunks to limit memory
    for start in range(0, total, chunk):
        end = min(start + chunk, total)
        win = patches[start:end]  # B x m x 3
        # Pairwise distances: B x m x m
        diffs = win[:, :, None, :] - win[:, None, :, :]
        dists = torch.sqrt((diffs * diffs).sum(dim=3) + 1e-12)
        sums = dists.sum(dim=2)
        idx = torch.argmin(sums, dim=1)
        out[start:end] = win[torch.arange(end - start, device=device), idx]

    out = out.view(h, w, 3).cpu().numpy()
    if np.issubdtype(img.dtype, np.integer):
        out = np.clip(out, 0, np.iinfo(img.dtype).max)
        return out.astype(img.dtype)
    return out.astype(img.dtype, copy=False)


def process_one(in_path: Path, out_path: Path, n: int, use_torch: bool, device: str, chunk: int) -> None:
    img = _read_image_lossless(in_path)
    if use_torch:
        out = vector_median_filter_torch(img, n, device=device, chunk=chunk)
    else:
        out = vector_median_filter_numpy(img, n)
    _write_image(out_path, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector Median Filter for RGB images")
    parser.add_argument("--input", type=Path, default=None, help="Input image path")
    parser.add_argument("--output", type=Path, default=None, help="Output image path")
    parser.add_argument("--input_dir", type=Path, default=None, help="Input directory with PNGs")
    parser.add_argument("--output_dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--n", type=int, default=3, help="Window size (odd integer)")
    parser.add_argument("--device", type=str, default=None, help="torch device, e.g. cuda or cpu")
    parser.add_argument("--chunk", type=int, default=4096, help="chunk size for torch VMF")
    parser.add_argument("--workers", type=int, default=4, help="number of loader threads")
    args = parser.parse_args()

    if args.input_dir is None and args.input is None:
        raise ValueError("Specify --input or --input_dir")

    # Decide device / torch usage
    use_torch = True
    device = args.device
    try:
        import torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            use_torch = False
            device = "cpu"
    except Exception:
        use_torch = False
        device = "cpu"

    if args.input_dir is not None:
        if args.output_dir is None:
            raise ValueError("--output_dir is required when using --input_dir")
        if not args.input_dir.exists():
            raise FileNotFoundError(str(args.input_dir))
        args.output_dir.mkdir(parents=True, exist_ok=True)

        png_paths = sorted(args.input_dir.rglob("*.png"))
        if not png_paths:
            raise RuntimeError(f"No PNG files found in {args.input_dir}")

        def _load_task(p: Path) -> tuple[Path, Path, np.ndarray]:
            img = _read_image_lossless(p)
            rel = p.relative_to(args.input_dir)
            out_path = args.output_dir / rel
            return p, out_path, img

        results = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futures = [ex.submit(_load_task, p) for p in png_paths]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Loading", unit="img"):
                results.append(fut.result())

        for _, out_path, img in tqdm(results, desc="Filtering", unit="img"):
            if use_torch:
                out = vector_median_filter_torch(img, args.n, device=device, chunk=args.chunk)
            else:
                out = vector_median_filter_numpy(img, args.n)
            _write_image(out_path, out)

        print("Processed:", len(png_paths))
        print("Output dir:", args.output_dir)
        if use_torch:
            print("Device:", device)
        else:
            print("Device: numpy (cpu)")
        return

    # Single image mode
    if args.input is None or args.output is None:
        raise ValueError("--input and --output are required for single image mode")
    if not args.input.exists():
        raise FileNotFoundError(str(args.input))

    process_one(args.input, args.output, args.n, use_torch, device, args.chunk)
    print("Saved:", args.output)
    if use_torch:
        print("Device:", device)
    else:
        print("Device: numpy (cpu)")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


DEFAULT_ROOT = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb")
DEFAULT_MSI_DIR = DEFAULT_ROOT / "msi_input"
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUT_DIR = DEFAULT_ROOT / "datavis"


def smooth_histogram(values: np.ndarray, low: float, high: float, bins: int = 120, sigma: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(values, bins=bins, range=(low, high))
    if sigma > 0:
        radius = max(1, int(round(sigma * 3)))
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
        kernel /= kernel.sum()
        hist = np.convolve(hist.astype(np.float64), kernel, mode="same")
    centers = (edges[:-1] + edges[1:]) / 2.0
    return centers, hist


def infer_jpg_path(npy_path: Path, jpg_dir: Path) -> Path:
    prefix = npy_path.stem.split("_", 1)[0]
    jpg_path = jpg_dir / f"{prefix}.jpg"
    if not jpg_path.exists():
        raise FileNotFoundError(f"Missing jpg for {npy_path.name}: {jpg_path}")
    return jpg_path


def load_sample(npy_path: Path, jpg_path: Path) -> tuple[np.ndarray, np.ndarray]:
    msi = np.load(npy_path)
    jpg = np.asarray(Image.open(jpg_path).convert("RGB"))
    if msi.ndim != 3 or msi.shape[-1] != 9:
        raise ValueError(f"Expected 9-channel MSI array, got shape {msi.shape}")
    return msi, jpg


def plot_msi_channels(
    msi: np.ndarray,
    jpg: np.ndarray,
    title: str,
    out_path: Path,
    low_q: float = 1.0,
    high_q: float = 99.0,
) -> None:
    fig = plt.figure(figsize=(18, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 1.35])

    # 1. 在循环外，基于全局 msi 数据计算统一的下界和上界
    global_lo, global_hi = np.percentile(msi, [low_q, high_q])
    if global_lo == global_hi:
        global_lo, global_hi = float(msi.min()), float(msi.max() + 1.0)

    # 2. 计算统一的横轴留白 (padding)
    pad = max((global_hi - global_lo) * 0.08, 1.0)

    for idx in range(9):
        row = idx // 3
        col = idx % 3
        ax = fig.add_subplot(gs[row, col])
        channel = msi[:, :, idx].reshape(-1)

        # 3. 直方图统计时，强制使用全局界限 global_lo 和 global_hi
        centers, counts = smooth_histogram(channel, global_lo, global_hi, bins=120, sigma=2.0)
        ax.plot(centers, counts, color=f"C{idx % 10}", linewidth=1.8)
        ax.fill_between(centers, counts, color=f"C{idx % 10}", alpha=0.22)

        # 4. 应用统一的 x 轴范围
        ax.set_xlim(global_lo - pad, global_hi + pad)
        
        ax.set_title(f"Channel {idx + 1}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

    ax_img = fig.add_subplot(gs[:, 3])
    ax_img.imshow(jpg)
    ax_img.set_title("Matched JPG")
    ax_img.axis("off")

    fig.suptitle(title, fontsize=14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 9-channel MSI histograms and the matched JPG side by side."
    )
    parser.add_argument("--npy", type=Path, default=None, help="Path to one 9-channel MSI npy file.")
    parser.add_argument("--jpg-dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output png path. Defaults to <out-dir>/<npy-stem>_channels.png",
    )
    parser.add_argument("--low-q", type=float, default=10.0, help="Lower percentile for x-axis limit.")
    parser.add_argument("--high-q", type=float, default=90.0, help="Upper percentile for x-axis limit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    npy_path = args.npy
    if npy_path is None:
        candidates = sorted(DEFAULT_MSI_DIR.glob("*.npy"))
        if not candidates:
            raise FileNotFoundError(f"No npy files found under {DEFAULT_MSI_DIR}")
        npy_path = candidates[0]

    jpg_path = infer_jpg_path(npy_path, args.jpg_dir)
    msi, jpg = load_sample(npy_path, jpg_path)

    out_path = args.out
    if out_path is None:
        out_path = args.out_dir / f"{npy_path.stem}_channels.png"

    title = f"{npy_path.stem}  |  {jpg_path.name}"
    plot_msi_channels(msi, jpg, title, out_path, args.low_q, args.high_q)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
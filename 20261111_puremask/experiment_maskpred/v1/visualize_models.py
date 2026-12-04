"""Render input/GT/RGB/UV/RGB+UV overlays from cached test predictions (CPU only)."""
import argparse
import torch
from pathlib import Path
from maskpred.comparison import render_comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-dir', type=Path, default=Path(__file__).resolve().parent / 'result')
    p.add_argument('--alpha', type=float, default=.3)
    a = p.parse_args()
    torch.set_num_threads(4)
    print(render_comparison(a.result_dir, a.alpha))


if __name__ == '__main__':
    main()

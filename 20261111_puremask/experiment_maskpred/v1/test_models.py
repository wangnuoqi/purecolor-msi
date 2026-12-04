"""Evaluate all three best-validation checkpoints on the same fixed test split."""
import argparse
from pathlib import Path
import torch
from maskpred.comparison import run_comparison, render_comparison


def main():
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=base / 'runs/v1_ddp_shared_rgbhist_luma601')
    p.add_argument('--output', type=Path, default=base / 'result')
    p.add_argument('--device', default=None, help='e.g. cuda:0 or cpu; uses one GPU, no torchrun')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--metrics-only', action='store_true', help='Skip automatic five-panel overlay generation')
    p.add_argument('--cpu-threads', type=int, default=None)
    a = p.parse_args()
    if a.cpu_threads is not None:
        if a.cpu_threads < 1: p.error('--cpu-threads must be positive')
        torch.set_num_threads(a.cpu_threads)
    run_comparison(a.run_dir, a.output, a.device, a.batch_size, a.workers)
    if not a.metrics_only:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        print(render_comparison(a.output), flush=True)


if __name__ == '__main__':
    main()

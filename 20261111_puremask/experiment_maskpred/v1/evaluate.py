"""Evaluate best validation checkpoint once on the fixed test split."""
import argparse
import torch
from maskpred.engine import evaluate_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device', default=None)
    p.add_argument('--benchmark-repeats', type=int, default=50)
    p.add_argument('--cpu-threads', type=int, default=None)
    a = p.parse_args()
    if a.benchmark_repeats < 1: p.error('--benchmark-repeats must be positive')
    if a.cpu_threads is not None:
        if a.cpu_threads < 1: p.error('--cpu-threads must be positive')
        torch.set_num_threads(a.cpu_threads)
    evaluate_checkpoint(a.checkpoint, a.device, a.benchmark_repeats)


if __name__ == '__main__':
    main()

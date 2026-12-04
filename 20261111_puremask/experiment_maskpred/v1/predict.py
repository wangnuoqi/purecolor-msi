"""Predict a native-size, already filtered sRGB image; export mask and validity."""
import argparse
import json
import torch
from maskpred.engine import predict_image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--image', required=True, help='Already bilateral-filtered RGB image')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default=None)
    p.add_argument('--cpu-threads', type=int, default=None)
    a = p.parse_args()
    if a.cpu_threads is not None:
        if a.cpu_threads < 1: p.error('--cpu-threads must be positive')
        torch.set_num_threads(a.cpu_threads)
    print(json.dumps(predict_image(a.checkpoint, a.image, a.output_dir, a.device), indent=2))


if __name__ == '__main__':
    main()

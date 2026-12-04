"""Train one variant on its assigned physical GPU pair with two-process NCCL DDP."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import torch

from maskpred import distributed
from maskpred.config import load_config
from maskpred.engine import VARIANTS, canonical_hash, protocol, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=VARIANTS, required=True)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    parser.add_argument('--output-dir', default='runs/v1_ddp_shared_rgbhist')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    if args.cpu_threads < 1: parser.error('--cpu-threads must be positive')
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error('--stop-after-epoch must be positive')
    if int(os.environ.get('WORLD_SIZE', '1')) != 2:
        parser.error('Launch training through torchrun --standalone --nproc_per_node=2')
    expected_pair = '0,1' if args.model == 'rgb' else '2,3'
    if os.environ.get('CUDA_VISIBLE_DEVICES') != expected_pair:
        parser.error(f'{args.model} requires physical CUDA_VISIBLE_DEVICES={expected_pair}; use launch_ddp.sh')

    torch.set_num_threads(args.cpu_threads)
    device = distributed.init_nccl()
    try:
        cfg = load_config(args.config)
        variants = (args.model,)
        root = Path(args.output_dir)
        common = distributed.primary_call(lambda: protocol(cfg, variants[0])); common.pop('variant')
        fingerprint = canonical_hash(common)
        guard = root/'comparison_protocol.json'

        def prepare_root():
            root.mkdir(parents=True, exist_ok=True)
            # RGB and UV jobs may initialize the same comparison root concurrently.
            with (root/'.comparison.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if guard.exists():
                    existing = json.loads(guard.read_text())
                    if existing['protocol_hash'] != fingerprint:
                        raise ValueError('Comparison root has a different protocol; use a new output directory')
                else:
                    guard.write_text(json.dumps({**common, 'protocol_hash': fingerprint}, indent=2)+'\n')

        distributed.primary_call(prepare_root)
        torch.distributed.barrier()
        if distributed.rank() == 0:
            print(f'GLOBAL_BATCH={cfg.batch_size} PER_RANK_BATCH={cfg.batch_size // 2} '
                  f'WORLD_SIZE=2 PROTOCOL_SHA256={fingerprint}', flush=True)
        for variant in variants:
            train(cfg, variant, root/variant, device=device, resume=args.resume,
                  stop_after_epoch=args.stop_after_epoch)
    finally:
        distributed.close()


if __name__ == '__main__':
    main()

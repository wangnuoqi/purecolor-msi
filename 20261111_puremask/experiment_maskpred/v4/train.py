"""Train V4 experiments with the configured input and mask architecture."""
import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
import torch

from maskpred import distributed
from maskpred.config import load_config
from maskpred.engine import canonical_hash, collect_data_audits, protocol, train

EXPERIMENT_GPUS = {
    'exp-a': '0,1',
    'exp-b': '2,3',
    'exp-c': '0,1',
    'exp-d': '2,3',
    'exp-e': '0,1',
    'exp-f': '2,3',
    'exp-g': '0,1',
    'exp-h': '2,3',
    'exp-i': '0,1',
    'exp-j': '2,3',
    'exp-k': '2,3',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=EXPERIMENT_GPUS, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--overwrite', action='store_true',
                        help='Delete this experiment output before starting a fresh run')
    parser.add_argument('--run-tag', help='Write this run under a separate output directory')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error('--resume and --overwrite cannot be used together')
    if args.cpu_threads < 1: parser.error('--cpu-threads must be positive')
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error('--stop-after-epoch must be positive')
    if int(os.environ.get('WORLD_SIZE', '1')) != 2:
        parser.error('Launch training through torchrun --standalone --nproc_per_node=2')
    expected_pair = EXPERIMENT_GPUS[args.experiment]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != expected_pair:
        parser.error(f'{args.experiment} requires physical CUDA_VISIBLE_DEVICES={expected_pair}; use launch_ddp.sh')

    torch.set_num_threads(args.cpu_threads)
    device = distributed.init_nccl()
    try:
        config_name = args.experiment.replace('-', '_')
        cfg = load_config(Path(__file__).with_name(f'config_{config_name}.json'))
        input_name = 'norm_srgb' if cfg.image_column == 'image_norm_srgb' else 'grayworld_gamma'
        # Exp-G intentionally reuses its historical output path; --overwrite
        # makes replacing the old fixed-anchor checkpoints explicit.
        model_name = ('_uv_difference_fusion' if cfg.uv_difference_fusion else
                      ('_gated_candidates_mean' if (cfg.group_regions or cfg.color_relations) else ''))
        root = Path(__file__).resolve().parent / 'runs' / args.experiment / (input_name + model_name)
        if args.run_tag:
            root = root.with_name(root.name + '_' + args.run_tag)
        audits = distributed.primary_call(lambda: collect_data_audits(cfg))
        common = distributed.primary_call(lambda: protocol(cfg, 'rgb', audits=audits))
        common.pop('variant')
        fingerprint = canonical_hash(common)
        guard = root/'comparison_protocol.json'

        def prepare_root():
            if args.overwrite and root.exists():
                shutil.rmtree(root)
            root.mkdir(parents=True, exist_ok=True)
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
                  f'WORLD_SIZE=2 CUDA_VISIBLE_DEVICES={os.environ["CUDA_VISIBLE_DEVICES"]} '
                  f'PROTOCOL_SHA256={fingerprint}', flush=True)
        train(cfg, 'rgb', root/'rgb', device=device, resume=args.resume, overwrite=args.overwrite,
              stop_after_epoch=args.stop_after_epoch, audits=audits)
    finally:
        distributed.close()


if __name__ == '__main__':
    main()

"""Infer V4 Exp-A/B on v3 GW + gamma PNGs and overlay each mask on paired JPGs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from tqdm.auto import tqdm

from maskpred.engine import load_checkpoint
from maskpred.features import valid_pixels

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / 'data/v3'
EXPERIMENTS = ('exp-a', 'exp-b')
RUNS = {'exp-a': 'grayworld_gamma', 'exp-b': 'grayworld_gamma_gated_candidates_mean'}


def paired_images(input_dir, display_dir):
    inputs = sorted(Path(input_dir).glob('*.png'))
    if not inputs:
        raise ValueError(f'No PNG inputs under {input_dir}')
    pairs = []
    for source in inputs:
        display = Path(display_dir) / (source.stem + '.jpg')
        if not display.is_file():
            raise FileNotFoundError(f'Missing paired JPG: {display}')
        pairs.append((source, display))
    return pairs


def display_mask(mask, size):
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        size, Image.Resampling.NEAREST)) > 0


def overlay(base, mask, alpha):
    result = base.astype(np.float32).copy()
    result[mask] = (1 - alpha) * result[mask] + alpha * np.array([178, 232, 178])
    return np.rint(result).clip(0, 255).astype(np.uint8)


def infer_one(model, cfg, device, source):
    with Image.open(source) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255
    with torch.inference_mode():
        valid = valid_pixels(tensor, cfg.input_color_space)
        output = model(tensor)
        logits = output['max_logits'] if isinstance(output, dict) else output
        mask = (logits.sigmoid() >= cfg.threshold) & valid
    return mask[0, 0].cpu().numpy(), valid[0, 0].cpu().numpy(), logits.sigmoid()[0, 0].cpu().numpy()


def run(args, experiments=EXPERIMENTS, runs=RUNS):
    if not 0 <= args.alpha <= 1:
        raise ValueError('--alpha must be in [0, 1]')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    pairs = paired_images(args.input_dir, args.display_dir)
    if args.limit:
        pairs = pairs[:args.limit]
    checkpoints = {exp: args.run_dir / exp / runs[exp] / 'rgb/best.pt' for exp in experiments}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Only completed runs have this marker. Remove it before writing any new files.
    summary_path = args.output_dir / 'summary.json'
    summary_path.unlink(missing_ok=True)
    metadata = {}
    for exp, checkpoint in checkpoints.items():
        model, cfg, ck, device = load_checkpoint(checkpoint, args.device)
        if cfg.input_color_space != 'srgb':
            raise ValueError(f'{exp} expects {cfg.input_color_space}, not sRGB-encoded input')
        root = args.output_dir / exp
        for folder in ('masks', 'validity', 'overlays', 'probabilities'):
            (root / folder).mkdir(parents=True, exist_ok=True)
        rows = []
        for source, display in tqdm(pairs, desc=exp, unit='image', dynamic_ncols=True):
            mask, valid, probability = infer_one(model, cfg, device, source)
            with Image.open(display) as image:
                base = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
            size = (base.shape[1], base.shape[0])
            if size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f'Input/JPG size mismatch for {source.stem}; no implicit resizing allowed')
            mask_path = root / 'masks' / f'{source.stem}.png'
            validity_path = root / 'validity' / f'{source.stem}.png'
            overlay_path = root / 'overlays' / f'{source.stem}.png'
            np.save(root / 'probabilities' / f'{source.stem}.npy', probability)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            Image.fromarray(valid.astype(np.uint8) * 255).save(validity_path)
            Image.fromarray(overlay(base, mask, args.alpha)).save(overlay_path)
            rows.append({'sample': source.stem, 'input': str(source.resolve()),
                         'display': str(display.resolve()),
                         'mask': str(mask_path.relative_to(args.output_dir)),
                         'validity': str(validity_path.relative_to(args.output_dir)),
                         'overlay': str(overlay_path.relative_to(args.output_dir)),
                         'valid_pixels': int(valid.sum()), 'predicted_pixels': int(mask.sum())})
        with (root / 'manifest.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata[exp] = {'checkpoint': str(checkpoint.resolve()),
                         'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         'epoch': ck['epoch'] + 1, 'threshold': cfg.threshold,
                         'samples': len(rows)}
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    comparison_dir = args.output_dir / 'comparison'
    comparison_dir.mkdir(exist_ok=True)
    for source, display in tqdm(pairs, desc='Comparison panels', unit='image'):
        with Image.open(display) as image:
            base = image.convert('RGB').copy()
        w, h = base.size
        panel_count = 1 + len(experiments)
        canvas = Image.new('RGB', (w * panel_count, h + 22), 'white')
        draw = ImageDraw.Draw(canvas)
        panels = [base]
        for exp in experiments:
            with Image.open(args.output_dir / exp / 'overlays' / f'{source.stem}.png') as image:
                panels.append(image.convert('RGB').copy())
        for i, (label, panel) in enumerate(zip(('JPG', *experiments), panels)):
            draw.text((i * w + 2, 4), label, fill='black')
            canvas.paste(panel, (i * w, 22))
        canvas.save(comparison_dir / f'{source.stem}.png')
    summary_path.write_text(json.dumps({
        'input_dir': str(args.input_dir.resolve()), 'display_dir': str(args.display_dir.resolve()),
        'samples': len(pairs), 'models': metadata, 'alpha': args.alpha,
        'mask_values': '0 background/invalid; 255 predicted foreground',
        'display': 'Paired JPG pixels preserved outside mask; green overlay inside mask.',
        'validity': 'v3 training rule, computed from model input; saved separately.',
        'metrics': 'No GT used; inference and visualization only.',
    }, indent=2) + '\n')
    print(f'Saved {len(pairs)} samples for {", ".join(experiments)} to {args.output_dir}', flush=True)


def main(experiments=EXPERIMENTS, runs=RUNS, input_variant='grayworld_gamma',
         output_name='v3_grayworld_gamma_ab'):
    parser = argparse.ArgumentParser(description=f'Infer V4 {", ".join(experiments)} and overlay masks on paired JPGs.')
    parser.add_argument('--input-dir', type=Path, default=DATA / input_variant)
    parser.add_argument('--display-dir', type=Path, default=DATA / 'jpg')
    parser.add_argument('--run-dir', type=Path, default=BASE / 'runs')
    parser.add_argument('--output-dir', type=Path, default=BASE / 'result' / output_name)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--alpha', type=float, default=.45)
    parser.add_argument('--limit', type=int, help='Process only the first N pairs for a quick check')
    parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    run(args, experiments=experiments, runs=runs)


if __name__ == '__main__':
    main()

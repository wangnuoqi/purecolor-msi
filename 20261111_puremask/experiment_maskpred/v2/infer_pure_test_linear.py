"""Preview v2 linear RGB-only predictions on sampled PCC pure-test PNGs."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

from maskpred.engine import load_checkpoint
from maskpred.features import valid_pixels


BASE = Path(__file__).resolve().parent
DEFAULT_INPUT = Path('/mnt/d/ResearchCode/AWB-alg/Color-Constancy-PCC/dataset/pure-test')
DEFAULT_CHECKPOINT = BASE / 'runs/rgb_validity/linear/rgb/best.pt'
DEFAULT_OUTPUT = BASE / 'result/pcc_pure_test_linear_100'
DEFAULT_DISPLAY = Path('/mnt/d/ResearchCode/Pure-Color/20261111_puremask/data/v3/jpg')


def display_rgb(linear_rgb):
    """Gray World in linear RGB, then sRGB transfer for viewing only."""
    x = linear_rgb.astype(np.float32) / 255.0
    means = x.mean(axis=(0, 1), dtype=np.float64)
    gray = means.mean()
    gains = np.divide(gray, means, out=np.ones(3), where=means > 0)
    balanced = np.clip(x * gains.astype(np.float32), 0, 1)
    encoded = np.where(balanced <= .0031308, 12.92 * balanced,
                       1.055 * np.power(balanced, 1 / 2.4) - .055)
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8), gains


def make_pair(display, mask, name, scale=6, display_label='Gray World + gamma'):
    h, w = mask.shape
    left = Image.fromarray(display).resize((w * scale, h * scale), Image.Resampling.NEAREST)
    overlay = display.astype(np.float32).copy()
    overlay[mask] = .55 * overlay[mask] + .45 * np.array([255, 42, 50])
    right = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).resize(
        (w * scale, h * scale), Image.Resampling.NEAREST)
    header = 48
    pair = Image.new('RGB', (w * scale * 2, h * scale + header), 'white')
    pair.paste(left, (0, header))
    pair.paste(right, (w * scale, header))
    draw = ImageDraw.Draw(pair)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 5), name, fill='black', font=font)
    draw.text((8, 27), display_label, fill='black', font=font)
    draw.text((w * scale + 8, 27), 'Prediction overlay', fill='black', font=font)
    return pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    p.add_argument('--display', type=Path, default=None,
                   help='Optional folder of display images for visualization overlays')
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--seed', type=int, default=20261119)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.count < 1 or args.batch_size < 1:
        p.error('--count and --batch-size must be positive')
    paths = sorted(path for path in args.input.iterdir()
                   if path.is_file() and path.suffix.lower() == '.png')
    if len(paths) < args.count:
        p.error(f'{args.input} has only {len(paths)} PNGs')
    chosen = random.Random(args.seed).sample(paths, args.count)
    display_paths = None
    if args.display is not None:
        display_by_stem = {}
        for path in args.display.iterdir():
            if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                display_by_stem[path.stem] = path
        missing = [path.name for path in chosen if path.stem not in display_by_stem]
        if missing:
            p.error(f'--display is missing {len(missing)} samples, e.g. {missing[0]}')
        display_paths = display_by_stem
    model, cfg, checkpoint, device = load_checkpoint(args.checkpoint, args.device)
    if checkpoint['variant'] != 'rgb' or cfg.image_column != 'image_linear':
        raise ValueError('Checkpoint must be the v2 RGB-only images_linear model')
    pair_dir = args.output / 'pairs'
    mask_dir = args.output / 'predictions'
    valid_dir = args.output / 'validity'
    for folder in (pair_dir, mask_dir, valid_dir):
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(chosen), args.batch_size), desc='Linear inference', unit='batch'):
            group = chosen[start:start + args.batch_size]
            arrays = []
            for path in group:
                with Image.open(path) as image:
                    arrays.append(np.asarray(image.convert('RGB'), dtype=np.uint8).copy())
            if len({array.shape for array in arrays}) != 1:
                raise ValueError('Selected images have differing sizes; batching requires one size')
            rgb = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().to(device) / 255
            valid = valid_pixels(rgb, cfg.input_color_space)
            prob = model(rgb).sigmoid()
            pred = ((prob >= cfg.threshold) & valid)[:, 0].cpu().numpy()
            validity = valid[:, 0].cpu().numpy()
            for path, array, mask, valid_mask in zip(group, arrays, pred, validity):
                name = path.stem
                if display_paths is not None:
                    with Image.open(display_paths[name]) as image:
                        display = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
                    gains = None
                else:
                    display, gains = display_rgb(array)
                make_pair(display, mask, path.name,
                          display_label='JPG display base' if display_paths is not None
                          else 'Gray World + gamma').save(pair_dir / f'{name}.png')
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_dir / f'{name}.png')
                Image.fromarray(valid_mask.astype(np.uint8) * 255).save(valid_dir / f'{name}.png')
                row = {'image': path.name, 'predicted_mask': f'predictions/{name}.png',
                             'validity_mask': f'validity/{name}.png', 'pair': f'pairs/{name}.png',
                             'mask_area_full_pct': 100 * float(mask.mean()),
                             'mask_area_valid_pct': 100 * float(mask.sum()) / max(1, valid_mask.sum()),
                             'valid_area_pct': 100 * float(valid_mask.mean())}
                if gains is None:
                    row['display_source'] = str(display_paths[name].resolve())
                else:
                    row['grayworld_gain_r'] = gains[0]
                    row['grayworld_gain_g'] = gains[1]
                    row['grayworld_gain_b'] = gains[2]
                rows.append(row)
    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'run.json').write_text(json.dumps({
        'input': str(args.input.resolve()), 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'count': args.count, 'seed': args.seed, 'threshold': cfg.threshold,
        'inference_input': 'original PNG uint8 divided by 255; no display processing',
        'display': ('display-folder images, overlay red' if display_paths is not None
                    else 'linear RGB Gray World then sRGB piecewise transfer; overlay red'),
    }, indent=2) + '\n')
    print(f'Saved {len(rows)} pairs and masks to {args.output}', flush=True)


if __name__ == '__main__':
    main()

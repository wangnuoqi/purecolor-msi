"""Infer v3 Gray World + gamma + bilateral inputs and visualize on matching JPGs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from infer_pure_test_linear import BASE, make_pair
from maskpred.engine import load_checkpoint
from maskpred.features import valid_pixels


CHECKPOINT = BASE / 'runs/rgb_validity/grayworld_gamma_bilateral/rgb/best.pt'
DEFAULT_INPUT = BASE.parent.parent / 'data/v3/grayworld_gamma_bilateral'
DEFAULT_DISPLAY = BASE.parent.parent / 'data/v3/jpg'
DEFAULT_OUTPUT = BASE / 'result/v3_test_grayworld_gamma_bilateral'


def image_paths(folder):
    return sorted(path for path in Path(folder).iterdir()
                  if path.is_file() and path.suffix.lower() in ('.png', '.jpg', '.jpeg'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--display', type=Path, default=DEFAULT_DISPLAY)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    paths = image_paths(args.input)
    if not paths:
        parser.error(f'No images found in {args.input}')
    display_by_stem = {path.stem: path for path in image_paths(args.display)}
    missing = [path.name for path in paths if path.stem not in display_by_stem]
    if missing:
        parser.error(f'{args.display} is missing {len(missing)} matching images, e.g. {missing[0]}')

    model, cfg, checkpoint, device = load_checkpoint(args.checkpoint, args.device)
    if checkpoint['variant'] != 'rgb' or cfg.image_column != 'image_grayworld_gamma_bilateral':
        raise ValueError('Checkpoint must be the matching v2 Gray World + gamma + bilateral RGB model')

    folders = {name: args.output / name for name in ('pairs', 'predictions', 'validity')}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(paths), args.batch_size),
                          desc='GW + gamma + bilateral inference', unit='batch', dynamic_ncols=True):
            group = paths[start:start + args.batch_size]
            arrays = []
            for path in group:
                with Image.open(path) as image:
                    arrays.append(np.asarray(image.convert('RGB'), dtype=np.uint8).copy())
            if len({array.shape for array in arrays}) != 1:
                raise ValueError('Input images have differing sizes; batching requires one size')
            rgb = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().to(device) / 255
            valid = valid_pixels(rgb, cfg.input_color_space)
            probabilities = model(rgb).sigmoid()
            predictions = ((probabilities >= cfg.threshold) & valid)[:, 0].cpu().numpy()
            valid_masks = valid[:, 0].cpu().numpy()

            for path, prediction, valid_mask in zip(group, predictions, valid_masks):
                name = path.stem
                display_path = display_by_stem[name]
                with Image.open(display_path) as image:
                    display = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
                if display.shape[:2] != prediction.shape:
                    raise ValueError(f'Display/input size mismatch for {name}')
                make_pair(display, prediction, path.name,
                          display_label='JPG display base').save(folders['pairs'] / f'{name}.png')
                Image.fromarray(prediction.astype(np.uint8) * 255).save(
                    folders['predictions'] / f'{name}.png')
                Image.fromarray(valid_mask.astype(np.uint8) * 255).save(
                    folders['validity'] / f'{name}.png')
                rows.append({
                    'sample': name,
                    'input': str(path.resolve()),
                    'display': str(display_path.resolve()),
                    'prediction': f'predictions/{name}.png',
                    'validity': f'validity/{name}.png',
                    'pair': f'pairs/{name}.png',
                    'pred_area_full_pct': 100 * float(prediction.mean()),
                    'pred_area_valid_pct': 100 * float(prediction.sum()) / max(1, valid_mask.sum()),
                    'valid_area_pct': 100 * float(valid_mask.mean()),
                })

    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'run.json').write_text(json.dumps({
        'input': str(args.input.resolve()),
        'display': str(args.display.resolve()),
        'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'count': len(rows),
        'threshold': cfg.threshold,
        'input_color_space': cfg.input_color_space,
        'inference_input': 'Pre-rendered Gray World + piecewise sRGB gamma + bilateral RGB; normalized by /255 only.',
        'display_policy': 'Same-stem JPG from --display; no display-side white balance or gamma processing.',
        'validity': 'Model input mean RGB >= 0.01 and max RGB <= 0.99.',
    }, indent=2) + '\n')
    print(f'Saved predictions and JPG-based visualizations for {len(rows)} images to {args.output}',
          flush=True)


if __name__ == '__main__':
    main()


"""Infer PCC pure-test PNGs with the v2 gamma + bilateral model."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from infer_pure_test_linear import BASE, make_pair
from maskpred.engine import load_checkpoint
from maskpred.features import valid_pixels

DATA_V1 = BASE.parent.parent / 'data/v1'
sys.path.insert(0, str(DATA_V1))
from generate_linearraw_mixed_preview import (  # noqa: E402
    bilateral_filter_rgb,
)

CHECKPOINT = BASE / 'runs/rgb_validity/gamma_bilateral/rgb/best.pt'
OUTPUT = BASE / 'result/pcc_pure_test_gamma_bilateral_100'
TRAIN_MANIFEST = DATA_V1 / 'generated_linearraw/manifest.csv'


def preprocessing_parameters(manifest):
    with manifest.open(newline='', encoding='utf-8-sig') as handle:
        row = next(csv.DictReader(handle))
    keys = ('exposure_target_p90', 'max_exposure_gain', 'bilateral_diameter',
            'bilateral_sigma_color', 'bilateral_sigma_space')
    values = {key: float(row[key]) for key in keys}
    values['bilateral_diameter'] = int(values['bilateral_diameter'])
    return values


def preprocess_gamma_input(gamma_rgb, parameters):
    """Gamma-encoded input: only the bilateral filter remains."""
    filtered = bilateral_filter_rgb(
        gamma_rgb, parameters['bilateral_diameter'], parameters['bilateral_sigma_color'],
        parameters['bilateral_sigma_space'])
    return filtered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        help='Gamma-encoded RGB PNG folder (e.g. data/v3/linear_gamma)')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--train-manifest', type=Path, default=TRAIN_MANIFEST)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    paths = sorted(path for path in args.input.iterdir()
                   if path.is_file() and path.suffix.lower() == '.png')
    if not paths:
        parser.error(f'{args.input} has no PNGs')
    parameters = preprocessing_parameters(args.train_manifest)
    model, cfg, checkpoint, device = load_checkpoint(args.checkpoint, args.device)
    if checkpoint['variant'] != 'rgb' or cfg.image_column != 'image_gamma_bilateral':
        raise ValueError('Checkpoint must be the v2 RGB-only gamma + bilateral model')
    folders = {name: args.output / name for name in ('pairs', 'predictions', 'validity')}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(paths), args.batch_size), desc='Gamma bilateral',
                          unit='batch', dynamic_ncols=True):
            group = paths[start:start + args.batch_size]
            arrays, inputs = [], []
            for path in group:
                with Image.open(path) as image:
                    array = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
                processed = preprocess_gamma_input(array, parameters)
                arrays.append(array)
                inputs.append(processed)
            rgb = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2).float().to(device) / 255
            valid = valid_pixels(rgb, cfg.input_color_space)
            prob = model(rgb).sigmoid()
            pred = ((prob >= cfg.threshold) & valid)[:, 0].cpu().numpy()
            validity = valid[:, 0].cpu().numpy()
            for path, array, mask, valid_mask in zip(group, arrays, pred, validity):
                name = path.stem
                display = array
                make_pair(display, mask, path.name,
                          display_label='gamma-encoded input').save(folders['pairs'] / f'{name}.png')
                Image.fromarray(mask.astype(np.uint8) * 255).save(folders['predictions'] / f'{name}.png')
                Image.fromarray(valid_mask.astype(np.uint8) * 255).save(folders['validity'] / f'{name}.png')
                rows.append({'image': path.name, 'predicted_mask': f'predictions/{name}.png',
                             'validity_mask': f'validity/{name}.png', 'pair': f'pairs/{name}.png',
                             'mask_area_full_pct': 100 * float(mask.mean()),
                             'mask_area_valid_pct': 100 * float(mask.sum()) / max(1, valid_mask.sum()),
                             'valid_area_pct': 100 * float(valid_mask.mean())})
    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'run.json').write_text(json.dumps({
        'input': str(args.input.resolve()), 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'count': len(paths), 'threshold': cfg.threshold,
        'inference_input': 'gamma-encoded PNG; bilateral filter; uint8 / 255',
        'preprocessing_parameters': parameters,
    }, indent=2) + '\n')
    print(f'Saved {len(rows)} pairs and masks to {args.output}', flush=True)


if __name__ == '__main__':
    main()


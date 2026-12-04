"""Infer PCC pure-test PNGs with the v2 Gray World + gamma + bilateral model."""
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

from infer_pure_test_linear import DEFAULT_INPUT, BASE, make_pair
from maskpred.engine import load_checkpoint
from maskpred.features import valid_pixels

DATA_V1 = BASE.parent.parent / 'data/v1'
sys.path.insert(0, str(DATA_V1))
from generate_linearraw_mixed_preview import (  # noqa: E402
    apply_auto_exposure, bilateral_filter_rgb, encode_piecewise_srgb, gray_world_linear,
)

CHECKPOINT = BASE / 'runs/rgb_validity/grayworld_gamma_bilateral/rgb/best.pt'
REFERENCE = BASE / 'result/pcc_pure_test_linear_100/manifest.csv'
OUTPUT = BASE / 'result/pcc_pure_test_grayworld_gamma_bilateral_100'
TRAIN_MANIFEST = DATA_V1 / 'generated_linearraw/manifest.csv'


def preprocessing_parameters(manifest):
    with manifest.open(newline='', encoding='utf-8-sig') as handle:
        row = next(csv.DictReader(handle))
    keys = ('exposure_target_p90', 'max_exposure_gain', 'bilateral_diameter',
            'bilateral_sigma_color', 'bilateral_sigma_space')
    values = {key: float(row[key]) for key in keys}
    values['bilateral_diameter'] = int(values['bilateral_diameter'])
    return values


def preprocess(linear_rgb, parameters):
    balanced, gains, _ = gray_world_linear(linear_rgb)
    exposed, exposure_gain = apply_auto_exposure(
        balanced, parameters['exposure_target_p90'], parameters['max_exposure_gain'])
    encoded = encode_piecewise_srgb(exposed)
    filtered = bilateral_filter_rgb(
        encoded, parameters['bilateral_diameter'], parameters['bilateral_sigma_color'],
        parameters['bilateral_sigma_space'])
    return filtered, gains, exposure_gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    with args.reference.open(newline='', encoding='utf-8-sig') as handle:
        names = [row['image'] for row in csv.DictReader(handle)]
    if len(names) != 100 or len(set(names)) != len(names):
        raise ValueError('Reference must contain 100 distinct images')
    paths = [args.input / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} reference images; first: {missing[0]}')
    parameters = preprocessing_parameters(TRAIN_MANIFEST)
    model, cfg, checkpoint, device = load_checkpoint(args.checkpoint, args.device)
    if checkpoint['variant'] != 'rgb' or cfg.image_column != 'image_grayworld_gamma_bilateral':
        raise ValueError('Checkpoint must be the v2 RGB-only Gray World + gamma + bilateral model')

    folders = {name: args.output / name for name in
               ('inputs', 'pairs', 'predictions', 'validity')}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(paths), args.batch_size), desc='Gray World gamma bilateral',
                          unit='batch'):
            group = paths[start:start + args.batch_size]
            processed = []
            gains_and_exposures = []
            for path in group:
                with Image.open(path) as image:
                    source = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
                filtered, gains, exposure = preprocess(source, parameters)
                processed.append(filtered)
                gains_and_exposures.append((gains, exposure))
            if len({image.shape for image in processed}) != 1:
                raise ValueError('Selected images have differing sizes; batching requires one size')
            rgb = torch.from_numpy(np.stack(processed)).permute(0, 3, 1, 2).float().to(device) / 255
            valid = valid_pixels(rgb, cfg.input_color_space)
            pred = ((model(rgb).sigmoid() >= cfg.threshold) & valid)[:, 0].cpu().numpy()
            validity = valid[:, 0].cpu().numpy()
            for path, display, mask, valid_mask, (gains, exposure) in zip(
                    group, processed, pred, validity, gains_and_exposures):
                filename = path.name
                Image.fromarray(display).save(folders['inputs'] / filename)
                Image.fromarray(mask.astype(np.uint8) * 255).save(folders['predictions'] / filename)
                Image.fromarray(valid_mask.astype(np.uint8) * 255).save(
                    folders['validity'] / filename)
                make_pair(display, mask, filename,
                          display_label='GW + gamma + bilateral').save(folders['pairs'] / filename)
                rows.append({
                    'image': filename, 'model_input': f'inputs/{filename}',
                    'predicted_mask': f'predictions/{filename}',
                    'validity_mask': f'validity/{filename}', 'pair': f'pairs/{filename}',
                    'mask_area_full_pct': 100 * float(mask.mean()),
                    'mask_area_valid_pct': 100 * float(mask.sum()) / max(1, valid_mask.sum()),
                    'valid_area_pct': 100 * float(valid_mask.mean()),
                    'grayworld_gain_r': float(gains[0]),
                    'grayworld_gain_g': float(gains[1]),
                    'grayworld_gain_b': float(gains[2]),
                    'exposure_gain': float(exposure),
                })
    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'run.json').write_text(json.dumps({
        'input': str(args.input.resolve()),
        'reference': str(args.reference.resolve()),
        'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'training_manifest': str(TRAIN_MANIFEST.resolve()),
        'preprocessing': parameters,
        'count': len(rows), 'threshold': cfg.threshold,
        'input_assumption': 'PCC PNG is treated as 8-bit linear RGB',
        'inference_input': 'Gray World in linear RGB; auto exposure; piecewise sRGB gamma; bilateral filter; uint8 / 255',
        'display': 'processed model input on left; same image with predicted mask overlaid on right',
    }, indent=2) + '\n')
    print(f'Saved {len(rows)} pairs, processed inputs and masks to {args.output}', flush=True)


if __name__ == '__main__':
    main()

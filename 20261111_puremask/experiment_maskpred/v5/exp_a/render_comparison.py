"""Render cached D/UV predictions as V4-style JPG comparison panels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=root / 'results/v3_norm_srgb_addv3_latest_snapshot')
    args = parser.parse_args()
    sys.path.insert(0, str(root.parents[1] / 'v4'))
    from infer_v3_grayworld_gamma import overlay
    from maskpred.features import valid_pixels
    metadata = json.loads((args.results / 'summary.json').read_text())
    inputs = Path(metadata['input'])
    displays = root / '../../../data/v3/jpg'
    output = args.results / 'comparison'
    output.mkdir(exist_ok=True)
    sources = {p.stem: p for p in inputs.iterdir()}
    files = sorted((args.results / 'probabilities').glob('*.npz'))
    for file in files:
        display = displays / (file.stem + '.jpg')
        with Image.open(display) as image:
            base = np.asarray(image.convert('RGB')).copy()
        source = sources[file.stem]
        with Image.open(source) as image:
            rgb = np.asarray(image.convert('RGB')).copy()
        valid = valid_pixels(torch.from_numpy(rgb).permute(2, 0, 1)[None].float()/255)[0, 0].numpy()
        with np.load(file) as probabilities:
            candidate = (probabilities['p_d'] >= .5) & valid
            final = candidate & (probabilities['selected_mask'] if 'selected_mask' in probabilities
                                 else probabilities['uv_keep'] >= .5)
        if base.shape[:2] != candidate.shape:
            raise ValueError(f'JPG/input shape mismatch: {file.stem}')
        h, w = candidate.shape
        canvas = Image.new('RGB', (3*w, h+22), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (name, panel) in enumerate(zip(('JPG', 'D base', 'D + UV'),
                (base, overlay(base, candidate, .45), overlay(base, final, .45)))):
            draw.text((i*w+2, 4), name, fill='black')
            canvas.paste(Image.fromarray(panel), (i*w, 22))
        canvas.save(output / (file.stem + '.png'))
    (output / 'render_info.json').write_text(json.dumps({
        'samples': len(files), 'epoch': metadata['epoch'], 'panels': ['JPG', 'D base', 'D + UV'],
        'style': 'V4 paired JPG, overlay RGB 178/232/178, alpha 0.45',
        'validity': 'V4 valid_pixels applied to both D and D+UV for display',
        'source_predictions': str(args.results.resolve()),
    }, indent=2))
    print(f'Saved {len(files)} comparisons to {output}', flush=True)


if __name__ == '__main__':
    main()

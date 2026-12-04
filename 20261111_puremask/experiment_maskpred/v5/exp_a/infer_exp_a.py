"""Compare frozen D and conservative D+UV on normalized sRGB images."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from train_exp_a import load_v4
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from uv_residual import ARCHITECTURE, UVResidualMLP, pixel_uv, select_candidate_region
from legacy_uv_residual import UVResidualMLP as LegacyUVResidualMLP, fuse_d_probability


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=str(root / 'runs/exp-a-addv3-candidate-groups/latest.pt'))
    parser.add_argument('--input', default=str(root / '../../../data/v3/norm_srgb_v2'))
    parser.add_argument('--output', default=str(root / 'results/v3_norm_srgb_v2_exp_a_latest'))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    # Read once: a concurrent training save cannot change this loaded checkpoint.
    payload = Path(args.checkpoint).read_bytes()
    ck = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
    cfg = ck['config']
    if cfg.get('validation_mode') == 'relations_only':
        raise ValueError('This checkpoint learns color relations only; this legacy region-selection inference entry is not applicable.')
    device = torch.device(args.device)
    d_path = Path(ck['d_checkpoint'])
    if not d_path.is_file():
        d_path = (root / cfg['d_checkpoint']).resolve()
    d_hash = hashlib.sha256(d_path.read_bytes()).hexdigest()
    if d_hash != ck['d_checkpoint_sha256']:
        raise ValueError('Frozen D checkpoint SHA256 mismatch')
    d_model, _, _ = load_v4(str(d_path), device)
    grouped = ck.get('architecture') == ARCHITECTURE
    if ck.get('architecture') not in (None, ARCHITECTURE):
        raise ValueError('Unsupported UV checkpoint architecture')
    model_class = UVResidualMLP if grouped else LegacyUVResidualMLP
    uv_model = model_class(cfg['embedding_dim'], cfg['hidden'], cfg.get('reference_count', 64)).to(device)
    uv_model.load_state_dict(ck['uv_model']); uv_model.eval()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise FileExistsError(f'Results already exist: {output}')
    for directory in ('d_mask', 'final_mask', 'removed_mask', 'probabilities', 'diagnostics'):
        (output / directory).mkdir(exist_ok=True)
    (output / 'uv_checkpoint_snapshot.pt').write_bytes(payload)
    paths = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
    if not paths:
        raise ValueError('No input images')
    rows = []
    for index, path in enumerate(paths):
        rgb = np.asarray(Image.open(path).convert('RGB')).copy()
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
        d = d_model(x)['max_probability'].float()
        if grouped:
            from train_exp_a import valid_pixels
            valid = valid_pixels(x, cfg['input_color_space'])
            selection = select_candidate_region(uv_model, pixel_uv(x, cfg['input_color_space']),
                d.masked_fill(~valid, 0), .5, cfg['similarity_threshold'], cfg['max_groups'])
            candidate, final = selection['candidate_mask'], selection['final_mask']
        else:
            uv = uv_model(pixel_uv(x, cfg['input_color_space']), d)['uv_keep_probability']
            candidate = d >= 0.5
            final = fuse_d_probability(d, uv, 0.5)
        assert not (final & ~candidate).any(), 'UV must never add D-rejected pixels'
        removed = candidate & ~final
        arrays = [value[0, 0].cpu().numpy() for value in (candidate, final, removed)]
        for directory, array in zip(('d_mask', 'final_mask', 'removed_mask'), arrays):
            Image.fromarray(array.astype(np.uint8) * 255).save(output / directory / (path.stem + '.png'))
        fields = {'p_d': d[0, 0].cpu().numpy()}
        if grouped:
            fields.update(selected_mask=final[0, 0].cpu().numpy(),
                          color_group_ids=selection['color_group_ids'][0, 0].cpu().numpy())
        else:
            fields['uv_keep'] = uv[0, 0].cpu().numpy()
        np.savez_compressed(output / 'probabilities' / (path.stem + '.npz'), **fields)
        panels = [rgb]
        for array, color in zip(arrays, ([0, 255, 0], [0, 255, 0], [255, 0, 0])):
            panel = rgb.copy()
            panel[array] = (0.5 * panel[array] + 0.5 * np.asarray(color)).astype(np.uint8)
            panels.append(panel)
        scale = max(1, 256 // rgb.shape[0])
        width, height = rgb.shape[1] * scale, rgb.shape[0] * scale
        canvas = Image.new('RGB', (width * 4, height + 32), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (panel, label) in enumerate(zip(panels, ('Input', 'D >= 0.5', 'D + UV', 'Removed by UV'))):
            canvas.paste(Image.fromarray(panel).resize((width, height), Image.Resampling.NEAREST), (i * width, 32))
            draw.text((i * width + 5, 8), label, fill='black')
        canvas.save(output / 'diagnostics' / (path.stem + '.jpg'), quality=92)
        rows.append({'sample': path.name, 'd_pixels': int(candidate.sum()), 'final_pixels': int(final.sum()),
                     'removed_pixels': int(removed.sum()), 'added_pixels': 0})
        if (index + 1) % 100 == 0:
            print(f'{index + 1}/{len(paths)}', flush=True)
    with (output / 'per_image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {'input': str(Path(args.input).resolve()), 'checkpoint': str(Path(args.checkpoint).resolve()),
               'checkpoint_sha256': hashlib.sha256(payload).hexdigest(), 'epoch': ck['epoch'],
               'checkpoint_validation': ck.get('validation'), 'd_checkpoint_sha256': d_hash,
               'architecture': ck.get('architecture', 'legacy_keep_head'),
               'd_threshold': 0.5, 'similarity_threshold': cfg.get('similarity_threshold'),
               'uv_keep_threshold': None if grouped else .5, 'images': len(rows),
               'changed_images': sum(r['removed_pixels'] > 0 for r in rows),
               'd_pixels': sum(r['d_pixels'] for r in rows),
               'removed_pixels': sum(r['removed_pixels'] for r in rows), 'added_pixels': 0,
               'note': 'No ground truth supplied; these are prediction counts, not accuracy metrics.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

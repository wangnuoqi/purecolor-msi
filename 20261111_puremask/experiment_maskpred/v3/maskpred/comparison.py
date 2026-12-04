"""Fixed-test comparison and offline five-panel overlays for all v1 models."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import PairDataset
from .engine import VARIANTS, canonical_hash, load_checkpoint, protocol
from .features import valid_pixels
from .objectives import Metrics


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_scores(pred, truth, valid):
    n = int(valid.sum())
    if not n:
        return {'iou': None, 'area_mae_pp': None, 'pred_area_pct': None, 'gt_area_pct': None}
    p, t = pred & valid, truth & valid
    union = int((p | t).sum())
    pa, ta = float(p.sum()) / n * 100, float(t.sum()) / n * 100
    return {'iou': float((p & t).sum()) / union if union else 1.,
            'area_mae_pp': abs(pa - ta), 'pred_area_pct': pa, 'gt_area_pct': ta}


def run_comparison(run_dir, output, device=None, batch_size=4, workers=4):
    if batch_size < 1 or workers < 0:
        raise ValueError('batch_size must be positive and workers nonnegative')
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    checkpoints = {v: run_dir / v / 'best.pt' for v in VARIANTS}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    # Only publish a manifest when every model has completed successfully.
    (output / 'comparison.json').unlink(missing_ok=True)
    results, per_image, reference = [], [], None
    with torch.inference_mode():
        for variant, path in checkpoints.items():
            print(f'{variant}: checking checkpoint and dataset protocol...', flush=True)
            model, cfg, ck, selected_device = load_checkpoint(path, device)
            if ck['variant'] != variant:
                raise ValueError(f'Unexpected variant in {path}')
            current = protocol(cfg, variant, execution=ck.get('execution'))
            fingerprint = canonical_hash({k: v for k, v in current.items() if k != 'variant'})
            if fingerprint != ck['protocol_hash']:
                raise ValueError(f'{variant}: dataset/config differs from training protocol')
            if reference is None:
                reference = fingerprint
                ds = PairDataset(cfg.split_csv, 'test', cfg.seed, augment=False)
                for i, row in enumerate(ds.rows):
                    per_image.append({'index': i, 'sample': row['sample'], 'image': row['image'],
                                      'mask': row['mask'], 'cache_file': f'{i:05d}.png'})
                split_csv = str(ds.csv)
                config, execution = cfg.normalized(), ck.get('execution')
            elif reference != fingerprint:
                raise ValueError('The three models do not share the same training/data protocol')
            cache = output / 'predictions' / variant
            cache.mkdir(parents=True, exist_ok=True)
            loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, shuffle=False)
            metrics, offset = Metrics(), 0
            for batch in tqdm(loader, desc=f'{variant} test', unit='batch', dynamic_ncols=True):
                rgb = batch['rgb'].to(selected_device)
                target = batch['target'].to(selected_device)
                valid = valid_pixels(rgb, cfg.input_color_space)
                outputs = model(rgb)
                logits = outputs['max_logits'] if isinstance(outputs, dict) else outputs
                metrics.update(logits, target, valid, cfg.threshold)
                pred = ((logits.sigmoid() >= cfg.threshold) & valid)[:, 0].cpu().numpy()
                truth, validity = (target[:, 0] > .5).cpu().numpy(), valid[:, 0].cpu().numpy()
                for j in range(len(pred)):
                    record = per_image[offset + j]
                    if record['sample'] != batch['sample'][j]:
                        raise ValueError('Test sample order differs between models')
                    scores = image_scores(pred[j], truth[j], validity[j])
                    record.update({f'{variant}_{k}': v for k, v in scores.items()})
                    Image.fromarray(pred[j].astype(np.uint8) * 255).save(cache / record['cache_file'])
                offset += len(pred)
            result = {'model': variant, **metrics.compute(), 'checkpoint': str(path),
                      'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'checkpoint_epoch': ck.get('epoch'), 'threshold': cfg.threshold}
            results.append(result)
            del model
    worst_count = max(1, math.ceil(sum(row.get('rgb_iou') is not None for row in per_image) * .25))
    for result in results:
        variant = result['model']
        scores = sorted(float(row[f'{variant}_iou']) for row in per_image
                        if row.get(f'{variant}_iou') not in (None, ''))
        result['iou_worst25pct'] = float(np.mean(scores[:worst_count])) if scores else None
        result['iou_worst25pct_count'] = min(worst_count, len(scores))
        print(json.dumps(result), flush=True)
    write_csv(output / 'metrics.csv', results)
    write_csv(output / 'per_image_metrics.csv', per_image)
    metadata = {'split': 'test', 'split_csv': split_csv, 'samples': len(ds),
                'protocol_hash': reference, 'precision': 'fp32',
                'config': config, 'execution': execution,
                'metrics': ('image-macro foreground IoU, precision, recall, and area MAE in percentage points; '
                            'iou_worst25pct is the mean IoU of the lowest-IoU 25% of valid test images; '
                            'invalid-only images skipped; empty/empty IoU, precision, recall=1; '
                            'zero predicted foreground with non-empty GT precision=0; '
                            'non-empty prediction with empty GT recall=0'),
                'models': results}
    (output / 'comparison.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def overlay(rgb, mask, alpha=.3):
    out = rgb.astype(np.float32).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array([0, 255, 0])
    return np.rint(out).clip(0, 255).astype(np.uint8)


def render_comparison(result_dir, alpha=.3):
    if not 0 < alpha < 1:
        raise ValueError('alpha must be between 0 and 1')
    root = Path(result_dir).resolve()
    meta = json.loads((root / 'comparison.json').read_text())
    ds = PairDataset(meta['split_csv'], 'test', augment=False)
    with (root / 'per_image_metrics.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(ds) or len(rows) != meta['samples']:
        raise ValueError('Cached test samples do not match the dataset')
    # Detect dataset edits before combining cached predictions with current images.
    from .config import Config
    current = protocol(Config(**meta['config']), 'rgb', execution=meta.get('execution'))
    color_space = meta['config'].get('input_color_space', 'srgb')
    if canonical_hash({k: v for k, v in current.items() if k != 'variant'}) != meta['protocol_hash']:
        raise ValueError('Dataset changed since testing; rerun test_models.py')
    outdir = root / 'visualizations'
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    index = []
    for i, record in enumerate(tqdm(rows, desc='Five-panel overlays', unit='image', dynamic_ncols=True)):
        item = ds[i]
        if item['sample'] != record['sample']:
            raise ValueError('Test order changed')
        rgb = np.rint(item['rgb'].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        valid = valid_pixels(item['rgb'][None], color_space)[0, 0].numpy()
        truth = (item['target'][0].numpy() > .5) & valid
        panels = [rgb, overlay(rgb, truth, alpha)]
        titles = ['Input RGB', 'GT']
        subtitles = ['', 'Green: pure region']
        for variant in VARIANTS:
            with Image.open(root / 'predictions' / variant / record['cache_file']) as im:
                mask = np.asarray(im) > 0
            if mask.shape != valid.shape:
                raise ValueError('Cached mask dimensions differ from input')
            panels.append(overlay(rgb, mask & valid, alpha))
            titles.append({'rgb': 'RGB + hist', 'uv': 'UV + hist', 'rgb_uv': 'RGB + UV + hist'}[variant])
            score, area = record[f'{variant}_iou'], record[f'{variant}_area_mae_pp']
            subtitles.append(f'IoU: {float(score):.4f} | Area error: {float(area):.2f} pp' if score else 'No valid pixels')
        h, w = rgb.shape[:2]
        canvas = Image.new('RGB', (5 * w + 6 * 8, h + 100), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), f"Sample: {record['sample']}", font=font, fill='black')
        for j, panel in enumerate(panels):
            x = 8 + j * (w + 8)
            draw.text((x, 32), titles[j], font=font, fill='black')
            canvas.paste(Image.fromarray(panel), (x, 58))
            draw.text((x, h + 65), subtitles[j], font=font, fill='black')
        filename = record['cache_file']
        canvas.save(outdir / filename)
        index.append({'file': filename, 'sample': record['sample']})
    write_csv(outdir / 'index.csv', index)
    return outdir

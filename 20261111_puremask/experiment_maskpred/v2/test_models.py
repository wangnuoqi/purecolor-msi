"""Evaluate all five RGB-only v2 best checkpoints on their fixed test splits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from maskpred.comparison import write_csv
from maskpred.data import PairDataset
from maskpred.engine import canonical_hash, load_checkpoint
from maskpred.features import valid_pixels
from maskpred.objectives import Metrics

EXPERIMENTS = ('linear_bilateral', 'linear', 'linear_grayworld_bilateral',
               'grayworld_gamma_bilateral', 'gamma_bilateral')


def image_scores(pred, truth, valid):
    """v1 per-image conventions: IoU, area MAE (pp), precision and recall."""
    n = int(valid.sum())
    if not n:
        return {'iou': None, 'area_mae_pp': None, 'pred_area_pct': None,
                'gt_area_pct': None, 'precision': None, 'recall': None}
    p, t = pred & valid, truth & valid
    union = int((p | t).sum())
    inter = int((p & t).sum())
    pa, ta = float(p.sum()) / n * 100, float(t.sum()) / n * 100
    pc, tc = int(p.sum()), int(t.sum())
    return {'iou': inter / union if union else 1.,
            'area_mae_pp': abs(pa - ta), 'pred_area_pct': pa, 'gt_area_pct': ta,
            'precision': inter / pc if pc else (1. if tc == 0 else 0.),
            'recall': inter / tc if tc else (1. if pc == 0 else 0.)}


def main():
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, default=base / 'runs/rgb_validity')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cpu', help='e.g. cuda:0 or cpu (default: cpu)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()
    if a.batch_size < 1 or a.workers < 0:
        p.error('--batch-size must be positive and --workers nonnegative')
    if a.output is None:
        a.output = base / 'result' / 'rgb_validity'
    a.output.mkdir(parents=True, exist_ok=True)
    # Only publish the summary after every model has completed successfully.
    (a.output / 'comparison.json').unlink(missing_ok=True)
    results, per_image, reference_rows = [], [], None
    with torch.inference_mode():
        for experiment in EXPERIMENTS:
            checkpoint = a.run_root / experiment / 'rgb' / 'best.pt'
            print(f'{experiment}: checking checkpoint and dataset protocol...', flush=True)
            model, cfg, ck, device = load_checkpoint(checkpoint, a.device)
            if ck['variant'] != 'rgb':
                raise ValueError(f'{experiment}: expected an RGB-only checkpoint')
            ds = PairDataset(cfg.split_csv, 'test', cfg.seed, augment=False,
                             image_column=cfg.image_column)
            if reference_rows is None:
                reference_rows = [(r['sample'], r['mask']) for r in ds.rows]
                for i, row in enumerate(ds.rows):
                    per_image.append({'index': i, 'sample': row['sample'], 'image': row['image'],
                                      'mask': row['mask'], 'cache_file': f'{i:05d}.png'})
            elif reference_rows != [(r['sample'], r['mask']) for r in ds.rows]:
                raise ValueError(f'{experiment}: test samples/masks differ from the first model')
            protocol_path = checkpoint.parent / 'protocol.json'
            audit_path = checkpoint.parent / 'data_audit.json'
            saved_protocol = json.loads(protocol_path.read_text())
            saved_audit = json.loads(audit_path.read_text())
            saved_hash = saved_protocol.pop('protocol_hash')
            saved_protocol.pop('variant', None)
            if (saved_hash != ck['protocol_hash']
                    or canonical_hash(saved_protocol) != saved_hash
                    or saved_audit['split_sha256'] != hashlib.sha256(ds.csv.read_bytes()).hexdigest()
                    or saved_protocol['image_column'] != cfg.image_column
                    or saved_protocol['config']['image_column'] != cfg.image_column):
                raise ValueError(f'{experiment}: checkpoint, saved run protocol and split CSV disagree')
            if experiment == EXPERIMENTS[0]:
                split_csv, config = str(ds.csv), cfg.normalized()
                execution = ck.get('execution')
            cache = a.output / 'predictions' / experiment
            cache.mkdir(parents=True, exist_ok=True)
            loader = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, shuffle=False)
            metrics, offset = Metrics(), 0
            for batch in tqdm(loader, desc=f'{experiment} test', unit='batch', dynamic_ncols=True):
                rgb = batch['rgb'].to(device)
                target = batch['target'].to(device)
                valid = valid_pixels(rgb, cfg.input_color_space)
                if valid.shape != target.shape:
                    raise ValueError(f'{experiment}: input validity and target shapes differ')
                logits = model(rgb)
                metrics.update(logits, target, valid, cfg.threshold)
                pred = ((logits.sigmoid() >= cfg.threshold) & valid)[:, 0].cpu().numpy()
                truth = (target[:, 0] > .5).cpu().numpy()
                validity = valid[:, 0].cpu().numpy()
                for j in range(len(pred)):
                    record = per_image[offset + j]
                    if record['sample'] != batch['sample'][j]:
                        raise ValueError(f'{experiment}: test sample order differs between models')
                    record.update({f'{experiment}_{k}': v for k, v in
                                   image_scores(pred[j], truth[j], validity[j]).items()})
                    Image.fromarray(pred[j].astype(np.uint8) * 255).save(cache / record['cache_file'])
                offset += len(pred)
            results.append({'model': experiment, **metrics.compute(),
                            'checkpoint': str(checkpoint),
                            'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            'checkpoint_epoch': ck.get('epoch'), 'threshold': cfg.threshold,
                            'split_csv': str(ds.csv), 'input_color_space': cfg.input_color_space,
                            'protocol_hash': ck['protocol_hash'],
                            'metric_validity': 'model_input'})
            del model
    worst_count = max(1, math.ceil(
        sum(r.get(f'{EXPERIMENTS[0]}_iou') is not None for r in per_image) * .25))
    for result in results:
        experiment = result['model']
        scores = sorted(float(r[f'{experiment}_iou']) for r in per_image
                        if r.get(f'{experiment}_iou') not in (None, ''))
        result['iou_worst25pct'] = float(np.mean(scores[:worst_count])) if scores else None
        result['iou_worst25pct_count'] = min(worst_count, len(scores))
        print(json.dumps(result), flush=True)
    write_csv(a.output / 'metrics.csv', results)
    write_csv(a.output / 'per_image_metrics.csv', per_image)
    (a.output / 'comparison.json').write_text(json.dumps({
        'split': 'test', 'split_csv': split_csv, 'samples': len(ds),
        'test_assignment_sha256': canonical_hash(reference_rows), 'precision': 'fp32',
        'config': config, 'execution': execution,
        'metric_validity': 'model_input',
        'validity_rule': 'Each model uses its own normalized RGB input; keep mean(R,G,B) >= 0.01 '
                         'and max(R,G,B) <= 0.99 for loss metrics and reported metrics.',
        'metrics': ('image-macro foreground IoU, precision, recall, and area MAE in percentage '
                    'points; iou_worst25pct is the mean IoU of the lowest-IoU 25% of valid test '
                    'images; invalid-only images skipped; empty/empty IoU, precision, recall=1; '
                    'zero predicted foreground with non-empty GT precision=0; non-empty prediction '
                    'with empty GT recall=0'),
        'models': results}, indent=2) + '\n')
    return a.output


if __name__ == '__main__':
    main()

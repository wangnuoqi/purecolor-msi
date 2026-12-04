"""Evaluate all five v2 RGB checkpoints on an external five-input manifest."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from maskpred.comparison import write_csv
from maskpred.engine import load_checkpoint
from maskpred.features import valid_pixels
from maskpred.objectives import Metrics


EXPERIMENTS = (
    'linear_bilateral', 'linear', 'linear_grayworld_bilateral',
    'grayworld_gamma_bilateral', 'gamma_bilateral',
)
IMAGE_COLUMNS = {
    'linear_bilateral': 'image_linear_bilateral',
    'linear': 'image_linear',
    'linear_grayworld_bilateral': 'image_linear_grayworld_bilateral',
    'grayworld_gamma_bilateral': 'image_grayworld_gamma_bilateral',
    'gamma_bilateral': 'image_gamma_bilateral',
}


def per_image_scores(pred, truth, valid):
    count = int(valid.sum())
    if count == 0:
        return {'iou': None, 'precision': None, 'recall': None, 'area_mae_pp': None,
                'pred_area_pct': None, 'gt_area_pct': None}
    pred, truth = pred & valid, truth & valid
    intersection = int((pred & truth).sum())
    union = int((pred | truth).sum())
    pred_count, truth_count = int(pred.sum()), int(truth.sum())
    pred_area = pred_count / count * 100
    gt_area = truth_count / count * 100
    return {
        'iou': intersection / union if union else 1.0,
        'precision': intersection / pred_count if pred_count else (1.0 if truth_count == 0 else 0.0),
        'recall': intersection / truth_count if truth_count else (1.0 if pred_count == 0 else 0.0),
        'area_mae_pp': abs(pred_area - gt_area),
        'pred_area_pct': pred_area,
        'gt_area_pct': gt_area,
    }


class ExternalManifestDataset(Dataset):
    def __init__(self, manifest, image_column):
        self.csv = Path(manifest).resolve()
        with self.csv.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            required = {'sample', 'mask', image_column}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f'Manifest is missing columns: {sorted(missing)}')
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f'Empty manifest: {self.csv}')
        samples = [row['sample'] for row in self.rows]
        if len(samples) != len(set(samples)):
            raise ValueError('Manifest contains duplicate sample names')
        for row in self.rows:
            for column in {image_column, 'mask'}:
                path = self.csv.parent / row[column]
                if not path.is_file():
                    raise FileNotFoundError(path)
        self.image_column = image_column

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.csv.parent / row[self.image_column]) as image:
            rgb = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
        with Image.open(self.csv.parent / row['mask']) as image:
            mask = np.asarray(image.convert('L'), dtype=np.uint8).copy()
        if rgb.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask size mismatch: {row['sample']}")
        if not np.isin(mask, (0, 1, 255)).all():
            raise ValueError(f"Nonbinary mask: {row['sample']}")
        item = {
            'rgb': torch.from_numpy(rgb).permute(2, 0, 1).float() / 255,
            'target': torch.from_numpy((mask > 0).copy()).unsqueeze(0).float(),
            'sample': row['sample'],
        }
        return item


def run(a):
    base = Path(__file__).resolve().parent
    run_root = a.run_root.resolve()
    manifest = a.manifest.resolve()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'comparison.json').unlink(missing_ok=True)
    summary, per_image = [], None

    with torch.inference_mode():
        for experiment in EXPERIMENTS:
            checkpoint = run_root / experiment / 'rgb' / 'best.pt'
            print(f'{experiment}: loading checkpoint and external manifest...', flush=True)
            model, cfg, ck, device = load_checkpoint(checkpoint, a.device)
            if ck['variant'] != 'rgb' or cfg.image_column != IMAGE_COLUMNS[experiment]:
                raise ValueError(f'{experiment}: checkpoint/input column does not match expected RGB model')
            ds = ExternalManifestDataset(manifest, cfg.image_column)
            if per_image is None:
                per_image = [{'index': i, 'sample': row['sample'], 'mask': row['mask']}
                             for i, row in enumerate(ds.rows)]
            elif [row['sample'] for row in ds.rows] != [row['sample'] for row in per_image]:
                raise ValueError('External manifest sample order changed between models')

            cache = output / 'predictions' / experiment
            cache.mkdir(parents=True, exist_ok=True)
            loader = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, shuffle=False)
            metrics, offset = Metrics(), 0
            for batch in tqdm(loader, desc=f'{experiment} test', unit='batch', dynamic_ncols=True):
                rgb = batch['rgb'].to(device)
                target = batch['target'].to(device)
                metric_valid = valid_pixels(rgb, cfg.input_color_space)
                logits = model(rgb)
                metrics.update(logits, target, metric_valid, cfg.threshold)
                pred = ((logits.sigmoid() >= cfg.threshold) & metric_valid)[:, 0].cpu().numpy()
                truth = (target[:, 0] > .5).cpu().numpy()
                validity = metric_valid[:, 0].cpu().numpy()
                for j in range(len(pred)):
                    record = per_image[offset + j]
                    if record['sample'] != batch['sample'][j]:
                        raise ValueError('External test sample order changed during loading')
                    scores = per_image_scores(pred[j], truth[j], validity[j])
                    record.update({f'{experiment}_{key}': value for key, value in scores.items()})
                    Image.fromarray(pred[j].astype(np.uint8) * 255).save(cache / f'{offset + j:05d}.png')
                offset += len(pred)

            scores = [row[f'{experiment}_iou'] for row in per_image
                      if row.get(f'{experiment}_iou') is not None]
            worst_count = max(1, math.ceil(len(scores) * .25)) if scores else 0
            result = {
                'model': experiment,
                **metrics.compute(),
                'iou_worst25pct': float(np.mean(sorted(scores)[:worst_count])) if scores else None,
                'iou_worst25pct_count': min(worst_count, len(scores)),
                'input_column': cfg.image_column,
                'input_color_space': cfg.input_color_space,
                'checkpoint': str(checkpoint),
                'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'checkpoint_epoch': ck.get('epoch'),
                'threshold': cfg.threshold,
                'metric_validity': 'model_input',
            }
            summary.append(result)
            print(json.dumps(result), flush=True)
            del model

    write_csv(output / 'metrics.csv', summary)
    write_csv(output / 'per_image_metrics.csv', per_image)
    (output / 'comparison.json').write_text(json.dumps({
        'manifest': str(manifest),
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'samples': len(per_image),
        'metric_validity': 'model_input',
        'validity_rule': 'Each model input independently uses normalized RGB mean >= 0.01 '
                         'and max RGB <= 0.99; the same per-input validity mask is applied '
                         'to prediction, GT, and all metrics.',
        'metrics': 'Image-macro IoU, precision, recall, area MAE percentage points, and lowest-IoU 25% mean.',
        'models': summary,
    }, indent=2) + '\n')
    print(f'Results saved to {output}', flush=True)


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, default=base / 'runs/rgb_validity')
    parser.add_argument('--output', type=Path, default=base / 'result/syndata_inputs_500')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('--batch-size must be positive and --workers nonnegative')
    run(args)


if __name__ == '__main__':
    main()

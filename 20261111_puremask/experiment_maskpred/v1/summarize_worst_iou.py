"""Derive lowest-quartile IoU summaries from cached per-image test metrics."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from maskpred.engine import VARIANTS


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lowest_quartile_mean(values):
    ordered = sorted(float(v) for v in values)
    k = min(len(ordered), max(1, math.ceil(len(ordered) * .25))) if ordered else 0
    return (float(np.mean(ordered[:k])) if k else None), k


def summarize(result_dir):
    root = Path(result_dir).resolve()
    per_image = read_csv(root / 'per_image_metrics.csv')
    summaries = read_csv(root / 'metrics.csv')
    protocol_path = root.parent.parent / 'runs' / 'v2_dngpreview_display_p3' / 'comparison_protocol.json'
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else None
    worst_rows = []
    for summary in summaries:
        variant = summary['model']
        valid = [row for row in per_image if row.get(f'{variant}_iou') not in ('', None)]
        valid.sort(key=lambda row: float(row[f'{variant}_iou']))
        mean_iou, k = lowest_quartile_mean(row[f'{variant}_iou'] for row in valid)
        selected = valid[:k]
        summary['iou_worst25pct'] = mean_iou
        summary['iou_worst25pct_count'] = k
        for rank, row in enumerate(selected, 1):
            worst_rows.append({'model': variant, 'rank': rank, 'sample': row['sample'],
                               'iou': row[f'{variant}_iou'],
                               'area_mae_pp': row.get(f'{variant}_area_mae_pp', '')})
    write_csv(root / 'metrics.csv', summaries)
    if worst_rows:
        write_csv(root / 'worst25pct_samples.csv', worst_rows)
    if protocol:
        cfg = dict(protocol['config'])
        split_csv = str(Path(cfg['split_csv']).resolve()) if cfg.get('split_csv') else ''
        config = {**cfg, 'split_csv': split_csv}
        report = {'split': 'test', 'split_csv': split_csv, 'samples': len(per_image),
                  'protocol_hash': protocol['protocol_hash'], 'precision': 'fp32',
                  'config': config, 'execution': protocol.get('execution'),
                  'metrics': ('image-macro IoU, precision, recall, area MAE; iou_worst25pct is mean IoU '
                              'over the lowest-IoU 25% of valid test images; invalid-only images skipped.'),
                  'models': [{k: (float(v) if k in {'iou','precision','recall','area_mae_pp','threshold','iou_worst25pct'} and v not in ('', None) else
                                 int(v) if k in {'count','skipped','checkpoint_epoch','iou_worst25pct_count'} and v not in ('', None) else v)
                              for k, v in row.items()} for row in summaries]}
        (root / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    for row in summaries:
        print(f"{row['model']}: iou_worst25pct={row['iou_worst25pct']:.6f} (n={row['iou_worst25pct_count']})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-dir', type=Path, default=Path(__file__).resolve().parent / 'result/v2_dngpreview_display_p3')
    args = p.parse_args()
    summarize(args.result_dir)


if __name__ == '__main__':
    main()

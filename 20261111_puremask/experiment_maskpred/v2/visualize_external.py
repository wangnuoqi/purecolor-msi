"""Render cached Linear-model predictions for external synthetic test results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm


MODEL = 'linear'
INPUT_COLUMN = 'image_linear'
PANEL_WIDTH = 10
TOP_MARGIN = 58
BOTTOM_MARGIN = 38
GAMMA = 1.0 / 2.4


def linear_to_srgb(rgb):
    """Apply the standard sRGB display transfer curve to normalized linear RGB."""
    x = np.asarray(rgb, dtype=np.float32).clip(0, 1)
    encoded = np.where(x <= 0.0031308, 12.92 * x,
                       1.055 * np.power(x, GAMMA) - 0.055)
    return np.rint(encoded.clip(0, 1) * 255).astype(np.uint8)


def select_quartiles(rows, model=MODEL, fraction=.25):
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0, 1]')
    groups = {}
    for key, metric, reverse in (
        ('lowest25_recall', f'{model}_recall', False),
        ('lowest25_precision', f'{model}_precision', False),
        ('highest25_iou', f'{model}_iou', True),
    ):
        eligible = [row for row in rows if row.get(metric) not in (None, '')]
        eligible.sort(key=lambda row: -float(row[metric]) if reverse else float(row[metric]))
        count = int(np.ceil(len(eligible) * fraction))
        groups[key] = eligible[:count]
    return groups


def apply_invalid_hatching(panel, invalid, spacing=8, thickness=2):
    panel = np.asarray(panel, dtype=np.uint8).copy()
    invalid = np.asarray(invalid, dtype=bool)
    if panel.ndim != 3 or panel.shape[:2] != invalid.shape:
        raise ValueError('Panel and invalid mask must have the same dimensions')
    # Light red tint establishes the excluded area; diagonal red lines make it legible.
    tint = np.array([255, 90, 90], dtype=np.float32)
    panel[invalid] = np.rint(panel[invalid].astype(np.float32) * .68 + tint * .32).astype(np.uint8)
    yy, xx = np.indices(invalid.shape)
    stripe = (xx + yy) % spacing < thickness
    panel[invalid & stripe] = (255, 0, 0)
    return panel


def overlay_foreground(rgb, mask, alpha=.34):
    result = np.asarray(rgb, dtype=np.float32).copy()
    mask = np.asarray(mask, dtype=bool)
    result[mask] = result[mask] * (1 - alpha) + np.array([0, 220, 80]) * alpha
    return np.rint(result).clip(0, 255).astype(np.uint8)


def build_triptych(display_rgb, truth, prediction, invalid, sample=''):
    display_rgb = np.asarray(display_rgb, dtype=np.uint8)
    truth, prediction, invalid = (np.asarray(value, dtype=bool)
                                  for value in (truth, prediction, invalid))
    if display_rgb.ndim != 3 or display_rgb.shape[2] != 3:
        raise ValueError('Input must be an HxWx3 RGB image')
    if any(mask.shape != display_rgb.shape[:2] for mask in (truth, prediction, invalid)):
        raise ValueError('Input, GT, prediction and invalid mask must have the same dimensions')

    panels = [display_rgb,
              overlay_foreground(display_rgb, truth & ~invalid),
              overlay_foreground(display_rgb, prediction & ~invalid)]
    panels = [apply_invalid_hatching(panel, invalid) for panel in panels]
    h, w = display_rgb.shape[:2]
    canvas = Image.new('RGB', (3 * w + 4 * PANEL_WIDTH, h + TOP_MARGIN + BOTTOM_MARGIN), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 9)
    except OSError:
        font = ImageFont.load_default()
    draw.text((PANEL_WIDTH, 5), f'{sample} | gamma display', font=font, fill='black')
    for index, (panel, title) in enumerate(zip(panels, ('Input', 'GT', 'Pred'))):
        x = PANEL_WIDTH + index * (w + PANEL_WIDTH)
        draw.text((x, 34), title, font=font, fill='black')
        canvas.paste(Image.fromarray(panel), (x, TOP_MARGIN))
    draw.text((PANEL_WIDTH, TOP_MARGIN + h + 8), 'Green: pure | Red hatch: ignored',
              font=font, fill='black')
    return np.asarray(canvas)


def _read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.uint8).copy()


def _valid_from_linear(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    return (x.mean(axis=2) >= .01) & (x.max(axis=2) <= .99)


def render_external_visualizations(result_dir, manifest_path=None, output_dir=None, fraction=.25):
    root = Path(result_dir).resolve()
    metadata_path = root / 'comparison.json'
    per_image_path = root / 'per_image_metrics.csv'
    if not metadata_path.is_file() or not per_image_path.is_file():
        raise FileNotFoundError(f'Missing completed test results under {root}')
    metadata = json.loads(metadata_path.read_text())
    if manifest_path is None:
        manifest_path = metadata.get('manifest')
    if not manifest_path:
        raise ValueError('Result metadata does not contain the input manifest path')
    manifest_path = Path(manifest_path).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else root / 'visualization'

    with manifest_path.open(newline='', encoding='utf-8-sig') as handle:
        manifest_rows = list(csv.DictReader(handle))
    with per_image_path.open(newline='', encoding='utf-8-sig') as handle:
        metric_rows = list(csv.DictReader(handle))
    metrics_by_sample = {row['sample']: row for row in metric_rows}
    if len(metrics_by_sample) != len(metric_rows) or len(manifest_rows) != len(metric_rows):
        raise ValueError('Manifest and per-image metrics must contain the same unique samples')
    if {row['sample'] for row in manifest_rows} != set(metrics_by_sample):
        raise ValueError('Manifest samples do not match the cached test metrics')
    prediction_dir = root / 'predictions' / MODEL
    groups = select_quartiles(metric_rows, MODEL, fraction)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for group_name, selected in groups.items():
        group_dir = output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        index_rows = []
        for rank, metric_row in enumerate(tqdm(selected, desc=group_name, unit='image', dynamic_ncols=True), 1):
            sample = metric_row['sample']
            source_row = next(row for row in manifest_rows if row['sample'] == sample)
            input_path = manifest_path.parent / source_row[INPUT_COLUMN]
            mask_path = manifest_path.parent / source_row['mask']
            prediction_path = prediction_dir / f"{int(metric_row['index']):05d}.png"
            for path in (input_path, mask_path, prediction_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            linear_rgb = _read_rgb(input_path)
            gt = _read_rgb(mask_path)[:, :, 0] > 0
            with Image.open(prediction_path) as image:
                pred = np.asarray(image.convert('L'), dtype=np.uint8) > 0
            valid = _valid_from_linear(linear_rgb)
            if gt.shape != valid.shape or pred.shape != valid.shape:
                raise ValueError(f'Image, GT and prediction sizes differ for {sample}')
            triptych = build_triptych(linear_to_srgb(linear_rgb / 255.0), gt, pred, ~valid, sample)
            filename = f'{rank:03d}_{sample}.png'
            Image.fromarray(triptych).save(group_dir / filename)
            index_rows.append({
                'rank': rank,
                'sample': sample,
                'file': filename,
                'recall': metric_row.get(f'{MODEL}_recall', ''),
                'precision': metric_row.get(f'{MODEL}_precision', ''),
                'iou': metric_row.get(f'{MODEL}_iou', ''),
            })
        with (group_dir / 'index.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]) if index_rows else
                                    ['rank', 'sample', 'file', 'recall', 'precision', 'iou'])
            writer.writeheader()
            writer.writerows(index_rows)
        summary.append({'group': group_name, 'count': len(index_rows), 'directory': str(group_dir)})

    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['group', 'count', 'directory'])
        writer.writeheader()
        writer.writerows(summary)
    (output_dir / 'metadata.json').write_text(json.dumps({
        'source_result': str(root),
        'manifest': str(manifest_path),
        'model': MODEL,
        'input_column': INPUT_COLUMN,
        'samples_per_group': int(np.ceil(len(metric_rows) * fraction)),
        'groups': summary,
        'display': 'Linear RGB input encoded with the standard sRGB transfer function for display.',
        'invalid_pixels': 'Recomputed from image_linear using mean(R,G,B) >= 0.01 and max(R,G,B) <= 0.99; red diagonal hatch marks the excluded area.',
        'predictions': 'Reused cached Linear model masks; no inference performed.',
    }, indent=2) + '\n')
    return output_dir


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, default=base / 'result/syndata_inputs_500_per_input')
    parser.add_argument('--manifest', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--fraction', type=float, default=.25)
    args = parser.parse_args()
    output = render_external_visualizations(args.result_dir, args.manifest, args.output, args.fraction)
    print(f'Visualizations saved to {output}', flush=True)


if __name__ == '__main__':
    main()

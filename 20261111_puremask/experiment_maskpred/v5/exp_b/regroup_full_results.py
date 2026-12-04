"""Regenerate existing full-image outputs with four-neighbor connectivity."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from infer_exp_b_full import (connected_components_by_color,
                             colorize_selected_components, render_comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    summary = json.loads((root / 'summary.json').read_text())
    inputs = Path(summary['input'])
    displays = inputs.parent / 'jpg'
    rows = list(csv.DictReader((root / 'per_image.csv').open()))
    # A diagonal contact splits; horizontal/vertical neighbors remain connected.
    probe, _ = connected_components_by_color(np.array([[1, 2], [2, 1]]))
    assert len(np.unique(probe)) == 4
    for row in tqdm(rows, desc='4-neighbor visualization'):
        stem = Path(row['sample']).stem
        path = root / 'color_groups' / f'{stem}.npz'
        with np.load(path) as cached:
            labels = cached['color_ids'].copy()
        display = displays / f'{stem}.jpg'
        if not display.is_file():
            display = inputs / row['sample']
        with Image.open(display) as image:
            base = np.asarray(image.convert('RGB')).copy()
        components, mapping = connected_components_by_color(labels)
        ids, counts = np.unique(components, return_counts=True)
        selected_ids = ids[(ids > 0) & (counts >= summary['area_threshold_percent'] / 100 * labels.size)]
        selected = np.isin(components, selected_ids)
        assert np.all(components > 0)
        np.savez_compressed(path, color_ids=labels, component_ids=components)
        Image.fromarray(selected.astype(np.uint8) * 255).save(root / 'selected_masks' / f'{stem}.png')
        Image.fromarray(colorize_selected_components(base, components, selected_ids)).save(
            root / 'selected_overlays' / f'{stem}.png')
        render_comparison(base, labels, components, mapping, selected, selected_ids,
                          root, stem, summary['area_threshold_percent'])
        row.update(connected_regions=len(mapping),
                   selected_component_ids=';'.join(map(str, selected_ids.tolist())),
                   selected_color_group_ids=';'.join(map(str, sorted({mapping[int(i)] for i in selected_ids}))),
                   selected_components=len(selected_ids), selected_pixels=int(selected.sum()),
                   selected_image_percent=float(100 * selected.mean()))
    with (root / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary['grouping'] = summary['grouping'].replace('8-connected', '4-connected')
    summary['area_threshold_rule'] = summary['area_threshold_rule'].replace('8-connected', '4-connected')
    summary['connectivity'] = 4
    summary['selected_overlay_style'] = 'distinct color per selected component'
    for key in ('connected_regions', 'selected_components', 'selected_image_percent'):
        summary[f'mean_{key}'] = float(np.mean([float(row[key]) for row in rows]))
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    temporary_zip = root / 'comparison.zip.tmp'
    with ZipFile(temporary_zip, 'w', compression=ZIP_DEFLATED) as archive:
        for path in sorted((root / 'comparison').glob('*.png')):
            archive.write(path, path.relative_to(root))
    with ZipFile(temporary_zip) as archive:
        assert len(archive.namelist()) == len(rows)
        assert archive.testzip() is None
    temporary_zip.replace(root / 'comparison.zip')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

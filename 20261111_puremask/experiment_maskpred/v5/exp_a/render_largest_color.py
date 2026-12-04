"""Add largest-color final output to cached relation visualizations."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from color_output import save_color_output

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=root/'results/v3_norm_srgb_v2_relations_latest')
    parser.add_argument('--display', type=Path, default=root/'../../../data/v3/jpg')
    args = parser.parse_args()
    rows = []
    for file in tqdm(sorted((args.results/'color_groups').glob('*.npz')), desc='Largest color group'):
        with np.load(file) as data:
            labels = data['color_ids']
        with Image.open(args.display/(file.stem+'.jpg')) as im:
            base = np.asarray(im.convert('RGB')).copy()
        rows.append(save_color_output(base, labels, args.results, file.stem, 'comparison_final'))
    if not rows:
        raise ValueError('No cached color groups')
    with (args.results/'per_image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary_path = args.results/'summary.json'
    summary = json.loads(summary_path.read_text())
    summary.update(final_selection='Largest color group by total pixel area; no connectivity constraint. Ties: lowest color ID.',
                   panels=['JPG', 'D base', 'UV color groups', 'Final selected group'],
                   final_selected_pixels=sum(r['selected_pixels'] for r in rows),
                   d_candidate_pixels=sum(r['candidate_pixels'] for r in rows),
                   notes='Diagnostic clustering cutoff not tuned on real images. Display colors label groups. Final selects all pixels of the largest group, including disconnected pieces.')
    summary_path.write_text(json.dumps(summary, indent=2)+'\n')
    print(f'Saved {len(rows)} four-panel comparisons, final overlays and masks.')


if __name__ == '__main__':
    main()

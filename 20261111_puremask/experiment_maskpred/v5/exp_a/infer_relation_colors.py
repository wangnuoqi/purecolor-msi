"""Visualize learned all-pairs colors inside D candidates, without representatives."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from color_output import save_color_output
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import torch
from tqdm.auto import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from train_exp_a import load_v4, valid_pixels
from uv_residual import ARCHITECTURE, UVResidualMLP, pixel_uv


def cluster_relations(probabilities, same_probability=.5):
    """Average linkage over all learned pair relations; no coordinates or seeds."""
    count = len(probabilities)
    if count <= 1:
        return np.ones(count, dtype=np.int32)
    distances = 1 - (probabilities + probabilities.T) * .5
    np.fill_diagonal(distances, 0)
    tree = linkage(squareform(distances.clip(0, 1), checks=False), method='average')
    labels = fcluster(tree, t=1-same_probability, criterion='distance')
    # Stable display IDs ordered by area; all groups are kept.
    groups, sizes = np.unique(labels, return_counts=True)
    ordering = sorted(zip(groups, sizes), key=lambda pair: (-pair[1], pair[0]))
    lookup = np.zeros(labels.max()+1, dtype=np.int32)
    for index, (label, _) in enumerate(ordering, 1):
        lookup[label] = index
    return lookup[labels]


@torch.inference_mode()
def infer_colors(model, uv, candidate, chunk=128, same_probability=.5):
    indices = candidate.flatten().nonzero().flatten()
    labels = np.zeros(candidate.shape[-2:], dtype=np.uint16)
    if not len(indices):
        return labels
    embeddings = model.embedding(uv).flatten(2).transpose(1, 2)[0, indices]
    probabilities = np.empty((len(indices), len(indices)), np.float32)
    for start in range(0, len(indices), chunk):
        scores = model.pair_logits(embeddings[start:start+chunk, None], embeddings[None])
        probabilities[start:start+chunk] = scores.float().sigmoid().cpu().numpy()
    labels.flat[indices.cpu().numpy()] = cluster_relations(probabilities, same_probability)
    return labels


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=root/'runs/exp-a-addv3-relations/latest.pt')
    parser.add_argument('--input', type=Path, default=root/'../../../data/v3/norm_srgb_v2')
    parser.add_argument('--display', type=Path, default=root/'../../../data/v3/jpg')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--same-probability', type=float, default=.5)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not 0 < args.same_probability < 1:
        parser.error('same-probability must lie in (0,1)')
    payload = args.checkpoint.read_bytes()
    ck = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
    if ck.get('architecture') != ARCHITECTURE:
        raise ValueError('Expected symmetric relation checkpoint')
    cfg, device = ck['config'], torch.device(args.device)
    d_path = Path(ck['d_checkpoint'])
    if not d_path.exists():
        d_path = (root/cfg['d_checkpoint']).resolve()
    if hashlib.sha256(d_path.read_bytes()).hexdigest() != ck['d_checkpoint_sha256']:
        raise ValueError('D checkpoint SHA mismatch')
    d_model, _, _ = load_v4(str(d_path), device)
    model = UVResidualMLP(cfg['embedding_dim'], cfg['hidden'], cfg.get('reference_count', 64)).to(device)
    model.load_state_dict(ck['uv_model']); model.eval()
    paths = sorted(args.input.glob('*.png'))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError('No PNG inputs')
    for path in paths:
        if not (args.display/(path.stem+'.jpg')).is_file():
            raise FileNotFoundError(path.stem+'.jpg')
    args.output.mkdir(parents=True, exist_ok=False)
    comparison = args.output/'comparison'; comparison.mkdir()
    groups_dir = args.output/'color_groups'; groups_dir.mkdir()
    (args.output/'uv_checkpoint_snapshot.pt').write_bytes(payload)
    from infer_v3_grayworld_gamma import overlay
    rows = []
    for path in tqdm(paths, desc=f'Latest epoch {ck["epoch"]}: candidate colors'):
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB')).copy()
        with Image.open(args.display/(path.stem+'.jpg')) as im:
            base = np.asarray(im.convert('RGB')).copy()
        if base.shape != rgb.shape:
            raise ValueError(f'JPG/input size mismatch: {path.stem}')
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device)/255
        probability = d_model(x)['max_probability'].float()
        candidate = (probability >= .5) & valid_pixels(x, cfg['input_color_space'])
        labels = infer_colors(model, pixel_uv(x, cfg['input_color_space']), candidate,
                              same_probability=args.same_probability)
        mask = candidate[0, 0].cpu().numpy()
        assert np.array_equal(labels > 0, mask), 'Color groups must cover exactly D candidates'
        np.savez_compressed(groups_dir/(path.stem+'.npz'), color_ids=labels,
                            p_d=probability[0, 0].cpu().numpy())
        rows.append(save_color_output(base, labels, args.output, path.stem))
    with (args.output/'per_image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {'epoch': ck['epoch'], 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(payload).hexdigest(), 'input': str(args.input.resolve()),
        'images': len(rows), 'relation_validation': ck.get('relation_validation'),
        'grouping': 'all candidate pairs; average-linkage; no representative pixels or connectivity',
        'same_probability': args.same_probability, 'd_threshold': .5, 'display_alpha': .45,
        'notes': 'Diagnostic clustering cutoff, not tuned on these real images. Final selects the color group of largest total area, including disconnected pieces. Display colors are per-image group labels, not predicted RGB.',
        'final_selection': 'largest color group by total area; no connectivity constraint; ties lowest ID',
        'mean_color_groups': float(np.mean([r['color_groups'] for r in rows]))}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

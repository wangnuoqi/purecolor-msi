"""Select the largest color group by total area, regardless of connectivity."""
import colorsys

import numpy as np
from PIL import Image, ImageDraw


def largest_color_group(labels):
    groups, counts = np.unique(labels[labels > 0], return_counts=True)
    if not len(groups):
        return np.zeros_like(labels, dtype=bool), 0
    # Equal areas: lowest group ID wins, deterministically.
    chosen = int(groups[counts.argmax()])
    return labels == chosen, chosen


def green_overlay(base, mask):
    result = base.astype(float).copy()
    result[mask] = .55*result[mask] + .45*np.array([178, 232, 178])
    return np.rint(result).clip(0, 255).astype(np.uint8)


def save_color_output(base, labels, output, stem, comparison_folder='comparison'):
    if base.shape[:2] != labels.shape:
        raise ValueError(f'JPG/group shape mismatch: {stem}')
    final, chosen = largest_color_group(labels)
    candidate = labels > 0
    assert not (final & ~candidate).any()
    colored = base.astype(float).copy()
    groups = np.unique(labels[candidate])
    for group in groups:
        tint = np.array(colorsys.hsv_to_rgb(((int(group)-1)*.61803398875+.08)%1, .75, .95))*255
        support = labels == group
        colored[support] = .55*colored[support] + .45*tint
    colored = np.rint(colored).clip(0, 255).astype(np.uint8)
    final_overlay = green_overlay(base, final)
    for name in (comparison_folder, 'final_overlays', 'final_masks'):
        (output/name).mkdir(exist_ok=True)
    Image.fromarray(final_overlay).save(output/'final_overlays'/(stem+'.png'))
    Image.fromarray(final.astype(np.uint8)*255).save(output/'final_masks'/(stem+'.png'))
    h, w = labels.shape
    canvas = Image.new('RGB', (4*w, h+34), 'white')
    draw = ImageDraw.Draw(canvas)
    titles = ('JPG', 'D base', 'UV', 'Final')
    panels = (base, green_overlay(base, candidate), colored, final_overlay)
    for i, (title, panel) in enumerate(zip(titles, panels)):
        canvas.paste(Image.fromarray(panel), (i*w, 34))
        draw.text((i*w+2, 2), title, fill='black')
    draw.text((2*w+2, 17), str(len(groups)), fill='black')
    draw.text((3*w+2, 17), f'{100*final.mean():.1f}%', fill='black')
    canvas.save(output/comparison_folder/(stem+'.png'))
    sizes = np.bincount(labels.flatten())[1:]
    return {'sample': stem, 'candidate_pixels': int(candidate.sum()), 'color_groups': len(groups),
            'selected_group_id': chosen, 'selected_pixels': int(final.sum()),
            'selected_image_percent': float(100*final.mean()),
            'selected_candidate_percent': float(100*final.sum()/max(1, candidate.sum())),
            'largest_group_pixels': int(final.sum()), 'singleton_groups': int((sizes == 1).sum())}

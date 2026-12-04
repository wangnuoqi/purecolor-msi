"""Render cached v3 Linear predictions over full-resolution original JPGs."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm


BASE = Path(__file__).resolve().parent
DEFAULT_RESULT = BASE / 'result/v3_test_linear'
DEFAULT_DISPLAY = BASE.parent.parent / 'data/v3/jpg_original'
DEFAULT_OUTPUT = DEFAULT_RESULT / 'visualization_jpg_original'


def resize_mask_nearest(mask, size):
    """Resize a binary mask to (width, height) without introducing soft labels."""
    mask_image = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
    resized = mask_image.resize(size, Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


def overlay_mask(base, mask, alpha=0.45):
    base = np.asarray(base, dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    if base.ndim != 3 or base.shape[2] != 3 or base.shape[:2] != mask.shape:
        raise ValueError('Base image and mask dimensions must match')
    output = base.astype(np.float32).copy()
    light_green = np.array([178, 232, 178], dtype=np.float32)
    output[mask] = (1 - alpha) * output[mask] + alpha * light_green
    return np.rint(output).clip(0, 255).astype(np.uint8)


def hatch_invalid(base, invalid, spacing=24, thickness=4):
    base = np.asarray(base, dtype=np.uint8).copy()
    invalid = np.asarray(invalid, dtype=bool)
    if base.ndim != 3 or base.shape[2] != 3 or base.shape[:2] != invalid.shape:
        raise ValueError('Base image and invalid mask dimensions must match')
    y, x = np.indices(invalid.shape)
    stripes = ((x + y) % spacing) < thickness
    base[invalid & stripes] = (255, 0, 0)
    return base


def render_one(base_path, prediction_path, validity_path, output_path, sample, quality=90):
    with Image.open(base_path) as image:
        base = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
    with Image.open(prediction_path) as image:
        pred = np.asarray(image.convert('L'), dtype=np.uint8) > 0
    with Image.open(validity_path) as image:
        valid = np.asarray(image.convert('L'), dtype=np.uint8) > 0
    target_size = (base.shape[1], base.shape[0])
    enlarged = resize_mask_nearest(pred & valid, target_size)
    invalid = ~resize_mask_nearest(valid, target_size)
    overlaid = overlay_mask(base, enlarged)
    overlaid = hatch_invalid(overlaid, invalid)

    header, footer, gutter = 72, 48, 24
    height, width = base.shape[:2]
    canvas = Image.new('RGB', (2 * width + gutter, height + header + footer), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 8), sample, fill='black', font=font)
    draw.text((12, 42), 'Original JPG', fill='black', font=font)
    draw.text((width + gutter + 12, 42), 'Linear model prediction', fill='black', font=font)
    canvas.paste(Image.fromarray(base), (0, header))
    canvas.paste(Image.fromarray(overlaid), (width + gutter, header))
    draw.text((12, header + height + 12),
              'Light green: predicted pure region | Red diagonal hatch: excluded as too dark or too bright',
              fill='black', font=font)
    canvas.save(output_path, format='JPEG', quality=quality, subsampling=0, optimize=True)


def render_job(job):
    base_path, prediction_path, validity_path, output_path, sample, quality = job
    render_one(base_path, prediction_path, validity_path, output_path, sample, quality)
    return {'sample': sample, 'file': output_path.name,
            'display': str(base_path.resolve()),
            'prediction': str(prediction_path.resolve()),
            'validity': str(validity_path.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, default=DEFAULT_RESULT)
    parser.add_argument('--display-dir', type=Path, default=DEFAULT_DISPLAY)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--quality', type=int, default=90)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    manifest_path = args.result_dir / 'manifest.csv'
    if not manifest_path.is_file():
        parser.error(f'Missing inference manifest: {manifest_path}')
    if not 1 <= args.quality <= 100 or args.workers < 1:
        parser.error('--quality must be in [1, 100] and --workers must be positive')

    with manifest_path.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        parser.error(f'No samples listed in {manifest_path}')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for row in tqdm(rows, desc='Original-resolution overlays', unit='image', dynamic_ncols=True):
        input_name = Path(row['image']).name
        sample = Path(input_name).stem
        base_path = args.display_dir / f'{sample}.jpg'
        prediction_path = args.result_dir / row['predicted_mask']
        validity_path = args.result_dir / row['validity_mask']
        if not base_path.is_file():
            raise FileNotFoundError(base_path)
        if not prediction_path.is_file():
            raise FileNotFoundError(prediction_path)
        if not validity_path.is_file():
            raise FileNotFoundError(validity_path)
        output_name = f'{sample}.jpg'
        output_path = args.output_dir / output_name
        jobs.append((base_path, prediction_path, validity_path, output_path, sample, args.quality))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        saved = list(tqdm(pool.map(render_job, jobs), total=len(jobs),
                          desc='Rendering overlays', unit='image', dynamic_ncols=True))

    with (args.output_dir / 'manifest.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(saved[0]))
        writer.writeheader()
        writer.writerows(saved)
    print(f'Saved {len(saved)} original-resolution visualizations to {args.output_dir}',
          flush=True)


if __name__ == '__main__':
    main()


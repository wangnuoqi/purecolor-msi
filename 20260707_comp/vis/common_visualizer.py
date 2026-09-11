from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import png


EPS = 1e-8
DISPLAY_GAMMA = 2.4
DEFAULT_PNG_DIR = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_png")
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/Data/jpg")
FRAME_TOKEN = "_1024x768_frameId_"


@dataclass(frozen=True)
class PredictionRow:
    sample_name: str
    primary_angular_error_deg: float
    pcnet_white_point: np.ndarray
    pcc_white_point: np.ndarray
    gt_white_point: np.ndarray


def parse_white_point(text: str) -> np.ndarray:
    values = np.asarray([float(item) for item in text.split(",")], dtype=np.float32)
    if values.shape != (3,):
        raise ValueError(f"Expected three white-point values, got: {text}")
    return values


def parse_prediction_rows(txt_path: Path) -> List[PredictionRow]:
    rows: List[PredictionRow] = []
    with txt_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = set(reader.fieldnames or [])
        error_columns = [name for name in ("pcc_angular_error_deg", "pcanet_angular_error_deg") if name in fieldnames]
        if len(error_columns) != 1:
            raise ValueError(f"Expected exactly one angular-error column in {txt_path}, got {sorted(fieldnames)}")
        error_column = error_columns[0]
        required = {
            "sample_name",
            error_column,
            "pcnet_pred_white_point",
            "pcc_pred_white_point",
            "gt_white_point",
        }
        missing = required.difference(fieldnames)
        if missing:
            raise ValueError(f"Missing required columns in {txt_path}: {sorted(missing)}")

        for record in reader:
            rows.append(
                PredictionRow(
                    sample_name=record["sample_name"],
                    primary_angular_error_deg=float(record[error_column]),
                    pcnet_white_point=parse_white_point(record["pcnet_pred_white_point"]),
                    pcc_white_point=parse_white_point(record["pcc_pred_white_point"]),
                    gt_white_point=parse_white_point(record["gt_white_point"]),
                )
            )
    return rows


def compute_channel_gains(white_point: np.ndarray) -> np.ndarray:
    wp = np.asarray(white_point, dtype=np.float32)
    if wp.shape != (3,):
        raise ValueError(f"Expected white point shape (3,), got {wp.shape}")
    r, g, b = wp
    return np.array([g / max(r, EPS), 1.0, g / max(b, EPS)], dtype=np.float32)


def angular_error_deg(pred_white_point: np.ndarray, gt_white_point: np.ndarray) -> float:
    pred = np.asarray(pred_white_point, dtype=np.float64)
    gt = np.asarray(gt_white_point, dtype=np.float64)
    if pred.shape != (3,) or gt.shape != (3,):
        raise ValueError(f"Expected white point shape (3,), got {pred.shape} and {gt.shape}")
    pred_norm = pred / max(float(np.linalg.norm(pred)), EPS)
    gt_norm = gt / max(float(np.linalg.norm(gt)), EPS)
    dot = float(np.clip(np.dot(pred_norm, gt_norm), -1.0, 1.0))
    return float(math.degrees(math.acos(dot)))


def sample_prefix(sample_name: str) -> str:
    return sample_name.split(FRAME_TOKEN, 1)[0]


def find_png_path(row: PredictionRow, png_dir: Path) -> Path:
    png_path = png_dir / f"{row.sample_name}.png"
    if not png_path.is_file():
        raise FileNotFoundError(f"Missing PNG for {row.sample_name}: {png_path}")
    return png_path


def find_jpg_path(row: PredictionRow, jpg_dir: Path) -> Path:
    prefix = sample_prefix(row.sample_name)
    matches = sorted(jpg_dir.glob(f"{prefix}*.jpg"))
    if not matches:
        raise FileNotFoundError(f"Missing JPG for {row.sample_name} using prefix {prefix}")
    return matches[0]


def read_png16(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        reader = png.Reader(file=handle)
        width, height, rows, info = reader.read()
        bitdepth = int(info.get("bitdepth", 0))
        planes = int(info.get("planes", 0))
        greyscale = bool(info.get("greyscale", False))
        alpha = bool(info.get("alpha", False))

        if greyscale:
            raise ValueError(f"Expected RGB PNG at {path}, got greyscale image")
        if bitdepth != 16:
            raise ValueError(f"Expected 16-bit PNG at {path}, got bitdepth {bitdepth}")

        row_list = [np.asarray(row, dtype=np.uint16) for row in rows]

    image = np.vstack(row_list).reshape(height, width, planes)
    if alpha:
        image = image[..., :3]
    if image.shape[-1] < 3:
        raise ValueError(f"Expected at least 3 channels at {path}, got shape {image.shape}")
    return image[..., :3]


def read_rgb_image(path: Path) -> np.ndarray:
    image = iio.imread(path)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"Expected HWC RGB image at {path}, got shape {image.shape}")
    return image[..., :3]


def apply_white_balance(image: np.ndarray, white_point: np.ndarray) -> np.ndarray:
    gains = compute_channel_gains(white_point).reshape(1, 1, 3)
    balanced = image.astype(np.float32) * gains
    return np.clip(balanced, 0.0, np.iinfo(np.uint16).max).astype(np.uint16)


def gamma_preview_uint8(image: np.ndarray, gamma: float = DISPLAY_GAMMA) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / float(np.iinfo(np.uint16).max)
        arr = np.clip(arr, 0.0, 1.0)
        arr = np.power(arr, 1.0 / gamma)
        return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)

    arr = arr.astype(np.float32)
    arr = arr - float(arr.min())
    max_value = float(arr.max())
    if max_value <= EPS:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = arr / max_value
    arr = np.power(np.clip(arr, 0.0, 1.0), 1.0 / gamma)
    return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def resize_rgb_uint8(image: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.shape[0] == target_height and arr.shape[1] == target_width:
        return arr
    resized = Image.fromarray(arr, mode="RGB").resize(
        (target_width, target_height),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)


def annotate_error(image: np.ndarray, angular_error_deg_value: float) -> np.ndarray:
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_image)
    font_size = max(18, pil_image.height // 18)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except OSError:
        font = ImageFont.load_default()
    text = f"{angular_error_deg_value:.2f}"
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    padding = max(6, font_size // 3)
    margin = max(6, font_size // 3)
    x1 = pil_image.width - text_width - padding * 2 - margin
    y1 = margin
    x2 = pil_image.width - margin
    y2 = y1 + text_height + padding * 2
    draw.rectangle((x1, y1, x2, y2), fill="white")
    draw.text((x1 + padding, y1 + padding), text, fill="black", font=font)
    return np.asarray(pil_image, dtype=np.uint8)


def render_comparison(
    jpg: np.ndarray,
    raw_png: np.ndarray,
    gt_wb: np.ndarray,
    pcc_wb: np.ndarray,
    pcnet_wb: np.ndarray,
    pcc_error_deg: float,
    pcnet_error_deg: float,
) -> np.ndarray:
    target_height, target_width = gt_wb.shape[:2]
    panels = [
        resize_rgb_uint8(gamma_preview_uint8(jpg, gamma=1.0), target_height, target_width),
        resize_rgb_uint8(gamma_preview_uint8(raw_png), target_height, target_width),
        resize_rgb_uint8(gamma_preview_uint8(gt_wb), target_height, target_width),
        annotate_error(resize_rgb_uint8(gamma_preview_uint8(pcc_wb), target_height, target_width), pcc_error_deg),
        annotate_error(resize_rgb_uint8(gamma_preview_uint8(pcnet_wb), target_height, target_width), pcnet_error_deg),
    ]
    return np.concatenate(panels, axis=1)


def save_rgb_image(image: np.ndarray, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(output_path, np.asarray(image))
    return output_path


def process_row(row: PredictionRow, png_dir: Path, jpg_dir: Path, output_dir: Path) -> Dict[str, Path]:
    png_path = find_png_path(row, png_dir)
    jpg_path = find_jpg_path(row, jpg_dir)

    png_image = read_png16(png_path)
    jpg_image = read_rgb_image(jpg_path)

    gt_wb = apply_white_balance(png_image, row.gt_white_point)
    pcc_wb = apply_white_balance(png_image, row.pcc_white_point)
    pcnet_wb = apply_white_balance(png_image, row.pcnet_white_point)
    comparison = render_comparison(
        jpg=jpg_image,
        raw_png=png_image,
        gt_wb=gt_wb,
        pcc_wb=pcc_wb,
        pcnet_wb=pcnet_wb,
        pcc_error_deg=angular_error_deg(row.pcc_white_point, row.gt_white_point),
        pcnet_error_deg=angular_error_deg(row.pcnet_white_point, row.gt_white_point),
    )

    output_path = output_dir / f"{row.sample_name}__comparison.png"
    save_rgb_image(comparison, output_path)
    return {"comparison_png": output_path}


def run_visualization(
    txt_path: Path,
    output_dir: Path,
    png_dir: Path = DEFAULT_PNG_DIR,
    jpg_dir: Path = DEFAULT_JPG_DIR,
    limit: int = 0,
) -> None:
    rows = parse_prediction_rows(txt_path)
    if limit > 0:
        rows = rows[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=1):
        process_row(row=row, png_dir=png_dir, jpg_dir=jpg_dir, output_dir=output_dir)
        print(f"[{index}/{len(rows)}] processed {row.sample_name}")


def build_parser(default_txt_path: Path, default_output_dir: Path, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--txt-path", type=Path, default=default_txt_path, help="Input txt path")
    parser.add_argument("--png-dir", type=Path, default=DEFAULT_PNG_DIR, help="Directory with 16-bit PNG inputs")
    parser.add_argument("--jpg-dir", type=Path, default=DEFAULT_JPG_DIR, help="Directory with JPG reference images")
    parser.add_argument("--output-dir", type=Path, default=default_output_dir, help="Directory for visualization outputs")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of samples to process")
    return parser


def run_cli(default_txt_path: Path, default_output_dir: Path, description: str) -> None:
    args = build_parser(default_txt_path, default_output_dir, description).parse_args()
    run_visualization(
        txt_path=args.txt_path,
        output_dir=args.output_dir,
        png_dir=args.png_dir,
        jpg_dir=args.jpg_dir,
        limit=args.limit,
    )

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .image_ops import preview_rgb_uint8, resize_rgb_uint8

COMPARISON_MAX_HEIGHT = 512


def _annotate_panel(image: np.ndarray, label: str) -> np.ndarray:
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_image)
    font_size = min(20, max(8, pil_image.height // 2, pil_image.width // 8))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except OSError:
        font = ImageFont.load_default()
    padding = max(3, font_size // 4)
    margin = max(3, font_size // 4)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x1 = margin
    y1 = margin
    x2 = max(x1 + 1, min(pil_image.width, x1 + text_width + padding * 2))
    y2 = max(y1 + 1, min(pil_image.height, y1 + text_height + padding * 2))
    draw.rectangle((x1, y1, x2, y2), fill="white")
    draw.text((x1 + padding, y1 + padding), label, fill="black", font=font)
    return np.asarray(pil_image, dtype=np.uint8)


def _format_model_label(model_name: str, angular_error_deg: float) -> str:
    return f"{model_name} {angular_error_deg:.2f}deg"


def render_multimodel_comparison(
    jpg: np.ndarray,
    raw_png: np.ndarray,
    gt_wb: np.ndarray,
    model_panels: list[tuple[str, np.ndarray, float]],
) -> np.ndarray:
    gt_height, gt_width = gt_wb.shape[:2]
    target_height = min(gt_height, COMPARISON_MAX_HEIGHT)
    target_width = max(1, round(gt_width * (target_height / gt_height)))
    panels = [
        _annotate_panel(
            resize_rgb_uint8(preview_rgb_uint8(jpg, gamma=1.0), target_height, target_width),
            "JPG",
        ),
        _annotate_panel(
            resize_rgb_uint8(preview_rgb_uint8(raw_png), target_height, target_width),
            "RAW",
        ),
        _annotate_panel(
            resize_rgb_uint8(preview_rgb_uint8(gt_wb), target_height, target_width),
            "GT",
        ),
    ]
    panels.extend(
        _annotate_panel(
            resize_rgb_uint8(preview_rgb_uint8(image), target_height, target_width),
            _format_model_label(model_name, angular_error_deg),
        )
        for model_name, image, angular_error_deg in model_panels
    )
    return np.concatenate(panels, axis=1)

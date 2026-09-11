from __future__ import annotations

import imageio.v3 as iio
import numpy as np
from PIL import Image
import png

EPS = 1e-8
DISPLAY_GAMMA = 2.4


def as_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
    return arr.astype(np.uint8)


def preview_rgb_uint8(image: np.ndarray, gamma: float = DISPLAY_GAMMA) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        normalized = arr.astype(np.float32) / float(np.iinfo(np.uint16).max)
        normalized = np.clip(normalized, 0.0, 1.0)
        corrected = np.power(normalized, 1.0 / gamma)
        return np.clip(np.round(corrected * 255.0), 0.0, 255.0).astype(np.uint8)

    normalized = arr.astype(np.float32)
    normalized = normalized - float(normalized.min())
    max_value = float(normalized.max())
    if max_value <= EPS:
        return np.zeros(arr.shape, dtype=np.uint8)
    normalized = normalized / max_value
    corrected = np.power(np.clip(normalized, 0.0, 1.0), 1.0 / gamma)
    return np.clip(np.round(corrected * 255.0), 0.0, 255.0).astype(np.uint8)


def compute_channel_gains(white_point: np.ndarray) -> np.ndarray:
    wp = np.asarray(white_point, dtype=np.float32)
    if wp.shape != (3,):
        raise ValueError(f"Expected white point shape (3,), got {wp.shape}")
    r, g, b = wp
    return np.asarray([g / max(r, EPS), 1.0, g / max(b, EPS)], dtype=np.float32)


def apply_white_balance(image: np.ndarray, white_point: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
    gains = compute_channel_gains(white_point).reshape(1, 1, 3)
    balanced = arr.astype(np.float32) * gains
    if np.issubdtype(arr.dtype, np.integer):
        max_value = float(np.iinfo(arr.dtype).max)
        return np.clip(balanced, 0.0, max_value).astype(arr.dtype)
    return np.clip(balanced, 0.0, None)


def resize_rgb_uint8(image: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
    if arr.shape[0] == target_height and arr.shape[1] == target_width:
        return arr
    resized = Image.fromarray(arr, mode="RGB").resize(
        (target_width, target_height),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)


def read_png_rgb(path: str | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(path, np.ndarray):
        arr = np.asarray(path)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
        return arr

    if isinstance(path, Image.Image):
        arr = np.asarray(path)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
        return arr

    with open(path, "rb") as handle:
        reader = png.Reader(file=handle)
        width, height, rows, info = reader.read()
        bitdepth = int(info.get("bitdepth", 0))
        planes = int(info.get("planes", 0))
        greyscale = bool(info.get("greyscale", False))
        alpha = bool(info.get("alpha", False))

        if greyscale:
            raise ValueError(f"Expected RGB PNG at {path}, got greyscale image")
        if bitdepth not in {8, 16}:
            raise ValueError(f"Expected 8-bit or 16-bit PNG at {path}, got bitdepth {bitdepth}")

        dtype = np.uint16 if bitdepth == 16 else np.uint8
        row_list = [np.asarray(row, dtype=dtype) for row in rows]

    image = np.vstack(row_list).reshape(height, width, planes)
    if alpha:
        image = image[..., :3]
    if image.shape[-1] < 3:
        raise ValueError(f"Expected at least 3 channels at {path}, got shape {image.shape}")
    return image[..., :3]


def read_rgb_image(path: str) -> np.ndarray:
    image = iio.imread(path)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"Expected HWC RGB image at {path}, got shape {image.shape}")
    return image[..., :3]

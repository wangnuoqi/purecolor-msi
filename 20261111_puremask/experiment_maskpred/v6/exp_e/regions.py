"""Build full-coverage regions by cutting grayscale-edge pixel connections."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def gray_otsu_edges(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the binary grayscale Sobel edges and their Otsu threshold."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image with shape H,W,3")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)
    threshold, edge = cv2.threshold(
        magnitude, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return edge, float(threshold)


def gray_otsu_regions(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Otsu-threshold Sobel magnitude and assign every edge pixel to a region."""
    edge, threshold = gray_otsu_edges(rgb)
    interior = edge == 0
    labels, count = ndimage.label(
        interior, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8))
    if count == 0:
        return np.ones(edge.shape, dtype=np.uint16), threshold

    nearest = ndimage.distance_transform_edt(
        ~interior, return_distances=False, return_indices=True)
    labels = labels[tuple(nearest)]
    return labels.astype(np.uint16), threshold

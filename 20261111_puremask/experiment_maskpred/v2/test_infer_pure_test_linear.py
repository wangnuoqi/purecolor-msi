import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_pure_test_linear import make_pair  # noqa: E402


def test_make_pair_uses_display_source_for_overlay():
    display = np.full((48, 64, 3), 200, dtype=np.uint8)
    mask = np.zeros((48, 64), dtype=bool)
    mask[10:20, 20:40] = True
    pair = np.asarray(make_pair(display, mask, 'name'))
    header = 48
    scale = 6
    overlay = pair[header + 10 * scale:header + 11 * scale, 64 * scale + 20 * scale:64 * scale + 21 * scale]
    # Overlay blends toward red (255, 42, 50): red channel rises, green drops.
    assert overlay[:, :, 0].mean() > 200
    assert overlay[:, :, 1].mean() < 200
    # Non-mask pixels keep the plain display color.
    plain = pair[header:header + 5 * scale, 64 * scale:64 * scale + 5 * scale]
    assert np.array_equal(plain, np.full(plain.shape, 200, dtype=np.uint8))

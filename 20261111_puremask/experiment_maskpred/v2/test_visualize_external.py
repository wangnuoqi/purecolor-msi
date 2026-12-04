import numpy as np
import pytest

from visualize_external import build_triptych, select_quartiles, linear_to_srgb


def test_selects_lowest_recall_precision_and_highest_iou_groups():
    rows = [
        {'sample': f's{i}', 'linear_recall': str(i / 8),
         'linear_precision': str((7 - i) / 8), 'linear_iou': str(i / 8)}
        for i in range(8)
    ]

    groups = select_quartiles(rows, 'linear', fraction=.25)

    assert [row['sample'] for row in groups['lowest25_recall']] == ['s0', 's1']
    assert [row['sample'] for row in groups['lowest25_precision']] == ['s7', 's6']
    assert [row['sample'] for row in groups['highest25_iou']] == ['s7', 's6']


def test_linear_input_is_gamma_encoded_for_display():
    linear = np.array([[[0.0, 0.0031308, 1.0]]], dtype=np.float32)

    displayed = linear_to_srgb(linear)

    assert displayed.dtype == np.uint8
    assert displayed[0, 0, 0] == 0
    assert 10 <= displayed[0, 0, 1] <= 15
    assert displayed[0, 0, 2] == 255


def test_triptych_marks_invalid_pixels_with_red_diagonal_hatching():
    base = np.full((16, 16, 3), 120, dtype=np.uint8)
    gt = np.zeros((16, 16), dtype=bool)
    pred = np.zeros_like(gt)
    invalid = np.zeros_like(gt)
    invalid[4:12, 4:12] = True

    triptych = build_triptych(base, gt, pred, invalid)

    assert triptych.shape[0] == 16 + 58 + 38
    assert triptych.shape[1] == 3 * 16 + 4 * 10
    assert np.any(np.all(triptych == [255, 0, 0], axis=2))
    with pytest.raises(ValueError, match='same dimensions'):
        build_triptych(base, gt, pred, invalid[:4])

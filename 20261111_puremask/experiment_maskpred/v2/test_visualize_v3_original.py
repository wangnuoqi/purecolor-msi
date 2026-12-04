import numpy as np

from visualize_v3_original import resize_mask_nearest, overlay_mask, hatch_invalid


def test_resize_mask_nearest_expands_label_pixels_without_blending():
    mask = np.array([[False, True], [True, False]])

    enlarged = resize_mask_nearest(mask, (4, 4))

    expected = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(enlarged, expected)


def test_prediction_overlay_is_light_green_and_changes_only_predicted_pixels():
    base = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.array([[True, False], [False, False]])

    result = overlay_mask(base, mask)

    assert tuple(result[0, 0]) == (135, 159, 135)
    np.testing.assert_array_equal(result[0, 1], base[0, 1])


def test_invalid_pixels_get_red_diagonal_hatching():
    base = np.full((16, 16, 3), 100, dtype=np.uint8)
    invalid = np.ones((16, 16), dtype=bool)

    result = hatch_invalid(base, invalid, spacing=8, thickness=2)

    assert np.any(np.all(result == (255, 0, 0), axis=2))
    assert np.any(np.all(result == (100, 100, 100), axis=2))

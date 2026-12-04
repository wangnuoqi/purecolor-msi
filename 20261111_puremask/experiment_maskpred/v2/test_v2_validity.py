import torch

from maskpred.features import valid_pixels
from maskpred.models import MaskPredictor


def test_validity_excludes_low_mean_and_any_saturated_channel():
    rgb = torch.tensor(
        [[[
            [0.009, 0.010, 0.20, 0.20],
        ], [
            [0.009, 0.010, 0.20, 0.20],
        ], [
            [0.009, 0.010, 0.99, 0.991],
        ]]],
        dtype=torch.float32,
    )

    valid = valid_pixels(rgb, 'display_p3')[0, 0, 0].tolist()

    assert valid == [False, True, True, False]
    assert torch.equal(valid_pixels(rgb, 'srgb'), valid_pixels(rgb, 'linear_rgb'))


def test_invalid_rgb_values_do_not_change_rgb_only_prediction():
    model = MaskPredictor('rgb', width=4).eval()
    first = torch.full((1, 3, 48, 64), 0.3)
    second = first.clone()
    first[0, :, 12, 17] = torch.tensor([1.0, 0.4, 0.4])
    second[0, :, 12, 17] = torch.tensor([1.0, 0.0, 0.0])

    with torch.no_grad():
        first_output = model(first)
        second_output = model(second)

    torch.testing.assert_close(first_output, second_output, rtol=0, atol=0)

import torch

from maskpred.features import valid_pixels
from maskpred.data import same_native_sizes


def test_native_size_check_ignores_different_split_counts():
    train_sizes = {'64x48': 5000}
    validation_sizes = {'64x48': 500}

    assert same_native_sizes(train_sizes, validation_sizes)


def test_native_size_check_rejects_different_dimensions():
    train_sizes = {'64x48': 5000}
    validation_sizes = {'128x96': 500}

    assert not same_native_sizes(train_sizes, validation_sizes)


def test_excludes_exactly_darkest_two_percent_per_image():
    values = torch.arange(100, dtype=torch.float32).reshape(1, 1, 10, 10) / 200
    rgb = values.repeat(1, 3, 1, 1)

    valid = valid_pixels(rgb)[0, 0]

    assert int((~valid).sum()) == 2
    assert not valid.flatten()[0]
    assert not valid.flatten()[1]
    assert valid.flatten()[2]


def test_dark_percentile_is_computed_independently_for_each_image():
    first = torch.arange(100, dtype=torch.float32).reshape(1, 1, 10, 10) / 200
    second = .5 + first / 4
    rgb = torch.cat((first.repeat(1, 3, 1, 1), second.repeat(1, 3, 1, 1)))

    valid = valid_pixels(rgb)

    assert int((~valid[0]).sum()) == 2
    assert int((~valid[1]).sum()) == 2
    assert valid[0].flatten()[2]
    assert valid[1].flatten()[2]


def test_excludes_pixels_with_absolute_mean_brightness_at_least_098():
    rgb = torch.tensor([[[[.97, .98, 1.0]], [[.97, .98, 1.0]], [[.97, .98, 1.0]]]])

    valid = valid_pixels(rgb)[0, 0, 0]

    assert valid.tolist() == [True, False, False]

import numpy as np
import torch

from maskpred.features import valid_pixels
from test_models import image_scores


def test_each_input_uses_its_own_validity_for_metric_calculation():
    # The same scene can have different valid pixels after input-specific processing.
    input_a = torch.tensor([[[[.5, 1., 0.]], [[.5, 1., 0.]], [[.5, 1., 0.]]]])
    input_b = torch.full((1, 3, 1, 3), .5)
    valid_a = valid_pixels(input_a)[0, 0].numpy()
    valid_b = valid_pixels(input_b)[0, 0].numpy()
    pred = np.array([[True, False, True]])
    truth = np.array([[True, True, False]])

    score_a = image_scores(pred, truth, valid_a)
    score_b = image_scores(pred, truth, valid_b)

    assert valid_a.tolist() == [[True, False, False]]
    assert valid_b.tolist() == [[True, True, True]]
    assert score_a['iou'] == 1.0
    assert score_b['iou'] == 1 / 3
    assert score_a['precision'] == score_a['recall'] == 1.0
    assert score_b['precision'] == score_b['recall'] == 0.5


def test_scores_only_use_the_given_input_valid_pixels():
    pred = np.array([[True, True, False]])
    truth = np.array([[False, True, True]])
    valid = np.array([[False, True, False]])
    score = image_scores(pred, truth, valid)
    assert score['iou'] == score['precision'] == score['recall'] == 1.0
    assert score['area_mae_pp'] == 0.0

import numpy as np
import torch

from infer_relation_colors import cluster_relations, infer_colors


def test_all_pair_colors_do_not_depend_on_pixel_order_or_connectivity():
    truth = np.array([0, 1, 0, 2, 1])
    scores = np.where(truth[:, None] == truth[None, :], .99, .01).astype(np.float32)
    labels = cluster_relations(scores)
    assert np.array_equal(labels[:, None] == labels[None, :], truth[:, None] == truth[None, :])
    permutation = np.array([3, 0, 4, 1, 2])
    shuffled = cluster_relations(scores[permutation][:, permutation])[np.argsort(permutation)]
    assert np.array_equal(shuffled[:, None] == shuffled[None, :], labels[:, None] == labels[None, :])


def test_empty_and_single_candidate_grouping():
    assert cluster_relations(np.empty((0, 0))).size == 0
    assert cluster_relations(np.ones((1, 1))).tolist() == [1]


def test_candidates_outside_do_not_influence_color_groups():
    class ExactColorModel:
        embedding = torch.nn.Identity()

        def pair_logits(self, x, y):
            return 30 * (.2 - (x-y).square().sum(-1))

    uv = torch.tensor([[[[0., 2., 0., 9.]], [[0., 2., 0., 9.]]]])
    candidate = torch.tensor([[[[True, True, True, False]]]])
    first = infer_colors(ExactColorModel(), uv, candidate)
    uv[:, :, :, -1] = -100
    second = infer_colors(ExactColorModel(), uv, candidate)
    assert np.array_equal(first, second)
    assert first[0, 0] == first[0, 2]
    assert first[0, 0] != first[0, 1]
    assert np.array_equal(first > 0, candidate[0, 0].numpy())

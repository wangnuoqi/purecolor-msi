from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_exp_b_full import infer_full_groups
from uv_residual import UVResidualMLP


def test_parallel_clustering_returns_same_full_image_groups():
    torch.manual_seed(318)
    model = UVResidualMLP(embedding_dim=4, hidden=8).eval()
    uv = torch.randn(1, 2, 5, 7)

    expected = infer_full_groups(model, uv, chunk=8, same_probability=.5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = infer_full_groups(model, uv, chunk=8, same_probability=.5,
                                   cluster_executor=pool)
        actual = future.result()

    np.testing.assert_array_equal(actual, expected)

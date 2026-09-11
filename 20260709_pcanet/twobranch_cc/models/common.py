import torch
from torch.nn import functional as F


def normalized_spatial_confidence(height: int, width: int, device, dtype) -> torch.Tensor:
    conf = torch.ones(1, 1, height, width, device=device, dtype=dtype)
    return conf / (height * width)


def aggregate_white_point(local_illum: torch.Tensor, conf_map: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    weighted_local = local_illum * conf_map
    white_point = weighted_local.sum(dim=(2, 3))
    return F.normalize(white_point, p=2, dim=1, eps=eps)

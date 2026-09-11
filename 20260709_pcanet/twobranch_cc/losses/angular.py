import torch


def angular_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred / (torch.norm(pred, dim=1, keepdim=True) + eps)
    target = target / (torch.norm(target, dim=1, keepdim=True) + eps)
    cosine = (pred * target).sum(dim=1).clamp(min=-1.0 + eps, max=1.0 - eps)
    return torch.acos(cosine).mean()

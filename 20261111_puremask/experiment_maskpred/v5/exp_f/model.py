"""Dense UV features for both ordinary colors and repeated pattern areas."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp_e.model import pixel_uv, sample_relation_pairs


ARCHITECTURE = "exp_f_multiscale_pattern_groups_v6"


def pixel_uv_luminance(rgb: torch.Tensor) -> torch.Tensor:
    """Return Exp-E UV plus linear RGB mean, all computed from normalized sRGB."""
    x = rgb.float()
    linear = torch.where(x <= .04045, x / 12.92,
                         ((x + .055) / 1.055).clamp_min(0).pow(2.4))
    luminance = linear.mean(dim=1, keepdim=True)
    return torch.cat((pixel_uv(rgb), luminance), dim=1)


def make_group_ids(instance_ids: torch.Tensor, pattern_mask: torch.Tensor) -> torch.Tensor:
    """Treat a multi-color pattern as one region; retain plain color IDs outside."""
    if instance_ids.ndim != 3 or pattern_mask.shape != instance_ids.shape:
        raise ValueError("Expected matching N,H,W instance_ids and pattern_mask")
    groups = instance_ids.long().clone()
    pattern = pattern_mask.bool()
    new_ids = groups.flatten(1).max(1).values + 1
    return torch.where(pattern, new_ids[:, None, None], groups)


class PatternRelation(nn.Module):
    """One dense embedding path for all pixels, independent of region type."""
    def __init__(self, embedding_dim: int = 16, branch_width: int = 16,
                 pair_hidden: int = 32):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(3, branch_width, 1), nn.ReLU())
        self.local = nn.Sequential(nn.Conv2d(3, branch_width, 3, padding=1), nn.ReLU())
        self.context7 = nn.Sequential(nn.Conv2d(3, branch_width, 7, padding=3), nn.ReLU())
        self.fuse = nn.Conv2d(branch_width * 3, embedding_dim, 1)
        self.pair = nn.Sequential(nn.Linear(embedding_dim * 3, pair_hidden),
                                  nn.ReLU(), nn.Linear(pair_hidden, 1))

    def embed(self, rgb: torch.Tensor) -> torch.Tensor:
        features_in = pixel_uv_luminance(rgb)
        features = torch.cat((self.center(features_in), self.local(features_in),
                              self.context7(features_in)), dim=1)
        return F.normalize(self.fuse(features), dim=1, eps=1e-6)

    def pair_logits(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        first, second = torch.broadcast_tensors(first, second)
        return self.pair(torch.cat(((first - second).abs(), first * second,
                                    (first + second) * .5), dim=-1)).squeeze(-1)

    def relation_loss(self, embedding: torch.Tensor, groups: torch.Tensor,
                      pairs_per_class: int = 1024,
                      negative_pairs_per_class: int = 2048) -> torch.Tensor:
        flat = embedding.flatten(2).transpose(1, 2)
        pair_indices, targets, eligible = sample_relation_pairs(
            groups, pairs_per_class, random=self.training,
            negative_pairs_per_class=negative_pairs_per_class)
        first = flat.gather(1, pair_indices[..., 0, None].expand(-1, -1, flat.shape[-1]))
        second = flat.gather(1, pair_indices[..., 1, None].expand(-1, -1, flat.shape[-1]))
        logits = self.pair_logits(first, second).float()
        terms = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        positive = eligible & targets.bool()
        negative = eligible & ~targets.bool()
        losses = []
        for index in range(len(groups)):
            classes = [terms[index][mask].mean() for mask in
                       (positive[index], negative[index]) if mask.any()]
            if classes:
                losses.append(torch.stack(classes).mean())
        return torch.stack(losses).mean() if losses else logits.sum() * 0

    def forward(self, rgb: torch.Tensor, groups: torch.Tensor | None = None,
                pairs_per_class: int = 1024,
                negative_pairs_per_class: int = 2048) -> dict[str, torch.Tensor]:
        embedding = self.embed(rgb)
        result = {"embedding": embedding}
        if groups is not None:
            result["loss"] = self.relation_loss(
                embedding, groups, pairs_per_class, negative_pairs_per_class)
        return result

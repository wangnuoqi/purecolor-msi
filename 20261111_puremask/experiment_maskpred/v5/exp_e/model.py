"""Full-image UV relation model with center, 3x3 and 7x7 views."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURE = "exp_e_multiscale_uv_sparse_balanced_pairs_v3"


@torch.no_grad()
def sample_relation_pairs(instance_ids: torch.Tensor, pairs_per_class: int = 1024,
                          random: bool = True,
                          negative_pairs_per_class: int | None = None):
    """Sample balanced same-ID and different-ID pixel pairs without an N x N matrix."""
    if instance_ids.ndim != 3:
        raise ValueError("Expected instance IDs with shape N,H,W")
    if pairs_per_class < 1:
        raise ValueError("pairs_per_class must be positive")
    if negative_pairs_per_class is None:
        negative_pairs_per_class = pairs_per_class
    if negative_pairs_per_class < 1:
        raise ValueError("negative_pairs_per_class must be positive")
    n = instance_ids.shape[0]
    all_pairs, all_targets, all_valid = [], [], []
    generator = None
    if not random:
        generator = torch.Generator(device=instance_ids.device).manual_seed(0)

    def sample_pixels(group_indices, counts, offsets, order):
        local = (torch.rand(group_indices.shape, device=instance_ids.device, generator=generator)
                 * counts[group_indices]).long()
        return order[offsets[group_indices] + local]

    for labels in instance_ids.reshape(n, -1):
        unique_ids, inverse = torch.unique(labels, sorted=True, return_inverse=True)
        group_count = unique_ids.numel()
        counts = torch.bincount(inverse, minlength=group_count)
        order = torch.argsort(inverse)
        offsets = counts.cumsum(0) - counts

        positive_groups = torch.nonzero(counts > 1, as_tuple=False).flatten()
        if positive_groups.numel():
            positive_weights = counts[positive_groups].float() * (counts[positive_groups].float() - 1)
            chosen = positive_groups[torch.multinomial(
                positive_weights, pairs_per_class, replacement=True, generator=generator)]
            first_local = (torch.rand((pairs_per_class,), device=labels.device, generator=generator)
                           * counts[chosen]).long()
            offset = (torch.rand((pairs_per_class,), device=labels.device, generator=generator)
                      * (counts[chosen] - 1)).long() + 1
            second_local = (first_local + offset) % counts[chosen]
            positive_pairs = torch.stack((order[offsets[chosen] + first_local],
                                          order[offsets[chosen] + second_local]), dim=1)
            positive_valid = torch.ones(pairs_per_class, dtype=torch.bool, device=labels.device)
        else:
            positive_pairs = torch.zeros((pairs_per_class, 2), dtype=torch.long, device=labels.device)
            positive_valid = torch.zeros(pairs_per_class, dtype=torch.bool, device=labels.device)

        if group_count > 1:
            first_group = torch.multinomial(counts.float(), negative_pairs_per_class,
                                            replacement=True, generator=generator)
            second_weights = counts.float()[None, :].expand(negative_pairs_per_class, -1).clone()
            second_weights.scatter_(1, first_group[:, None], 0)
            second_group = torch.multinomial(second_weights, 1, generator=generator).squeeze(1)
            negative_pairs = torch.stack((sample_pixels(first_group, counts, offsets, order),
                                          sample_pixels(second_group, counts, offsets, order)), dim=1)
            negative_valid = torch.ones(negative_pairs_per_class, dtype=torch.bool,
                                        device=labels.device)
        else:
            negative_pairs = torch.zeros((negative_pairs_per_class, 2), dtype=torch.long, device=labels.device)
            negative_valid = torch.zeros(negative_pairs_per_class, dtype=torch.bool, device=labels.device)

        all_pairs.append(torch.cat((positive_pairs, negative_pairs), dim=0))
        all_targets.append(torch.cat((torch.ones(pairs_per_class, device=labels.device),
                                      torch.zeros(negative_pairs_per_class, device=labels.device))))
        all_valid.append(torch.cat((positive_valid, negative_valid)))
    return torch.stack(all_pairs), torch.stack(all_targets), torch.stack(all_valid)


def pixel_uv(rgb: torch.Tensor) -> torch.Tensor:
    """Log chroma of gamma-encoded sRGB, using Exp-B's transfer convention."""
    x = rgb.float()
    linear = torch.where(x <= .04045, x / 12.92,
                         ((x + .055) / 1.055).clamp_min(0).pow(2.4))
    log = (linear + 1e-9).log()
    uv = torch.cat((log[:, :1] - log[:, 1:2],
                    log[:, 2:3] - log[:, 1:2]), 1)
    return uv.masked_fill(~torch.isfinite(uv), 0)


class MultiScaleUVRelation(nn.Module):
    def __init__(self, embedding_dim: int = 16, branch_width: int = 16,
                 pair_hidden: int = 32):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(2, branch_width, 1), nn.ReLU())
        self.local = nn.Sequential(nn.Conv2d(2, branch_width, 3, padding=1), nn.ReLU())
        self.context = nn.Sequential(
            nn.Conv2d(2, branch_width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(branch_width, branch_width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(branch_width, branch_width, 3, padding=1), nn.ReLU())
        self.fuse = nn.Conv2d(branch_width * 3, embedding_dim, 1)
        self.pair = nn.Sequential(nn.Linear(embedding_dim * 3, pair_hidden),
                                  nn.ReLU(), nn.Linear(pair_hidden, 1))

    def embed(self, rgb: torch.Tensor) -> torch.Tensor:
        uv = pixel_uv(rgb)
        features = torch.cat((self.center(uv), self.local(uv), self.context(uv)), 1)
        return F.normalize(self.fuse(features), dim=1, eps=1e-6)

    def pair_logits(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        first, second = torch.broadcast_tensors(first, second)
        return self.pair(torch.cat(((first - second).abs(), first * second,
                                    (first + second) * .5), -1)).squeeze(-1)

    def relation_loss(self, embedding: torch.Tensor, ids: torch.Tensor,
                      pairs_per_class: int = 1024) -> torch.Tensor:
        flat = embedding.flatten(2).transpose(1, 2)
        labels = ids.flatten(1)
        pair_indices, targets, eligible = sample_relation_pairs(
            ids, pairs_per_class, random=self.training)
        first = flat.gather(1, pair_indices[..., 0, None].expand(-1, -1, flat.shape[-1]))
        second = flat.gather(1, pair_indices[..., 1, None].expand(-1, -1, flat.shape[-1]))
        logits = self.pair_logits(first, second).float()
        terms = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        positive_mask = eligible & targets.bool()
        negative_mask = eligible & ~targets.bool()
        positive_sum = terms.masked_fill(~positive_mask, 0).sum(1)
        negative_sum = terms.masked_fill(~negative_mask, 0).sum(1)
        positive_count = positive_mask.sum(1)
        negative_count = negative_mask.sum(1)
        has_positive = positive_count > 0
        has_negative = negative_count > 0
        class_count = has_positive.to(torch.float32) + has_negative.to(torch.float32)
        per_image = ((positive_sum / positive_count.clamp_min(1)) * has_positive
                     + (negative_sum / negative_count.clamp_min(1)) * has_negative)
        return (per_image / class_count.clamp_min(1)).mean()

    def forward(self, rgb: torch.Tensor, ids: torch.Tensor | None = None,
                pairs_per_class: int = 1024) -> dict[str, torch.Tensor]:
        embedding = self.embed(rgb)
        result = {"embedding": embedding}
        if ids is not None:
            result["loss"] = self.relation_loss(embedding, ids, pairs_per_class)
        return result

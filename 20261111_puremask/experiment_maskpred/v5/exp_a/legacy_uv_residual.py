"""Lightweight full-image UV relation model for V5 Exp-A."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def fuse_d_probability(d_probability, uv_keep_probability, threshold=0.5):
    """Apply UV only to D's hard foreground candidate, never recover D background."""
    if d_probability.shape != uv_keep_probability.shape:
        raise ValueError("D and UV probabilities must have identical shapes")
    candidate = d_probability >= threshold
    return candidate & (uv_keep_probability >= threshold)


class UVResidualMLP(nn.Module):
    """全图 UV pair MLP; the final keep head is only applied to D candidates."""

    def __init__(self, embedding_dim=8, hidden=32, reference_count=64):
        super().__init__()
        self.reference_count = reference_count
        self.embedding = nn.Sequential(nn.Conv2d(2, embedding_dim, 1), nn.ReLU())
        self.pair = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.keep = nn.Sequential(
            nn.Linear(embedding_dim + 4, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        nn.init.zeros_(self.keep[-1].weight)
        nn.init.constant_(self.keep[-1].bias, 4.0)

    def forward(self, uv, d_probability, valid=None):
        if uv.ndim != 4 or uv.shape[1] != 2 or d_probability.shape != (uv.shape[0], 1, uv.shape[2], uv.shape[3]):
            raise ValueError("Expected UV N2HW and D probability N1HW")
        n, _, h, w = uv.shape
        if valid is None:
            valid = torch.ones_like(d_probability, dtype=torch.bool)
        emb = self.embedding(uv)
        flat = emb.flatten(2).transpose(1, 2)
        flat_uv = uv.flatten(2).transpose(1, 2)
        flat_valid = valid.flatten(1)
        count = min(self.reference_count, h * w)
        indices = torch.linspace(0, h * w - 1, count, device=uv.device).round().long()
        refs = flat[:, indices]
        query = flat[:, :, None, :]
        reference = refs[:, None, :, :]
        pair_input = torch.cat((query.expand(-1, -1, count, -1),
                                reference.expand(-1, h * w, -1, -1),
                                (query - reference).abs()), dim=-1)
        relation_logits = self.pair(pair_input).squeeze(-1)
        relation_probability = relation_logits.sigmoid()
        relation_mean = relation_probability.mean(-1, keepdim=True)
        flat_d = d_probability.flatten(2).transpose(1, 2)
        keep_input = torch.cat((flat, flat_uv, relation_mean, flat_d), dim=-1)
        keep_logits = self.keep(keep_input).transpose(1, 2).reshape(n, 1, h, w)
        return {
            'uv_embedding': emb,
            'relation_logits': relation_logits.reshape(n, h, w, count),
            'reference_indices': indices,
            'uv_keep_logits': keep_logits,
            'uv_keep_probability': keep_logits.sigmoid(),
        }


def uv_instance_relation_loss(relation_logits, reference_indices, instance_ids, valid):
    """Supervise full-image query/reference pairs by same/different image-local ID."""
    n, height, width, references = relation_logits.shape
    relation_logits = relation_logits.reshape(n, height * width, references)
    labels = instance_ids.long().reshape(n, -1)
    query_labels = labels[:, :, None]
    reference_labels = labels.gather(1, reference_indices.expand(n, -1))[:, None, :]
    query_valid = valid.flatten(1)[:, :, None]
    reference_valid = valid.flatten(1).gather(1, reference_indices.expand(n, -1))[:, None, :]
    eligible = query_valid & reference_valid
    eligible &= ~torch.arange(height * width, device=relation_logits.device)[:, None].eq(
        reference_indices[None, :])[None]
    same = query_labels.eq(reference_labels)
    terms = F.binary_cross_entropy_with_logits(
        relation_logits.float(), same.float(), reduction='none')
    image_terms = []
    for i in range(n):
        classes = []
        for mask in (eligible[i] & same[i], eligible[i] & ~same[i]):
            if mask.any():
                classes.append(terms[i][mask].mean())
        if classes:
            image_terms.append(torch.stack(classes).mean())
    return torch.stack(image_terms).mean() if image_terms else relation_logits.sum() * 0


def pixel_uv(rgb, color_space="srgb"):
    """Compute per-pixel log-chroma UV using the same convention as V4."""
    if color_space not in ("srgb", "display_p3"):
        raise ValueError(f"Unsupported UV color space: {color_space}")
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        x = rgb.float()
        linear = torch.where(x <= 0.04045, x / 12.92,
                             ((x + 0.055) / 1.055).clamp_min(0).pow(2.4))
        log = (linear + 1e-9).log()
        uv = torch.cat((log[:, :1] - log[:, 1:2], log[:, 2:3] - log[:, 1:2]), dim=1)
        return uv.masked_fill(~torch.isfinite(uv), 0)


def candidate_keep_loss(keep_logits, d_probability, target, valid, threshold=0.5):
    """Supervise UV only where D selected a candidate; D misses are ignored."""
    candidate = (d_probability >= threshold) & valid.bool()
    if not candidate.any():
        return keep_logits.sum() * 0
    labels = target.bool() & candidate
    return F.binary_cross_entropy_with_logits(keep_logits[candidate].float(), labels[candidate].float())

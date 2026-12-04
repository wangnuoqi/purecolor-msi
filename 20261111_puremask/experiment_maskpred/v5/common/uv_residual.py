"""Full-image color relation learning; candidate-only color grouping at inference."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "v5_a_candidate_color_groups_v2"


class UVResidualMLP(nn.Module):
    """Pixel MLP plus symmetric pair classifier. No mask/keep prediction head."""
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64,
                 input_channels=2):
        super().__init__()
        if reference_count < 1:
            raise ValueError("reference_count must be positive")
        self.reference_count = reference_count
        self.input_channels = input_channels
        self.embedding = nn.Sequential(nn.Conv2d(input_channels, embedding_dim, 1), nn.ReLU())
        self.pair = nn.Sequential(nn.Linear(embedding_dim * 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def pair_logits(self, query, reference):
        # Symmetry is exact: neither argument is a special 'target reference'.
        query, reference = torch.broadcast_tensors(query, reference)
        return self.pair(torch.cat(((query-reference).abs(), query*reference,
                                    (query+reference)*.5), -1)).squeeze(-1)

    def forward(self, uv, reference_indices=None, reference_valid=None):
        if uv.ndim != 4 or uv.shape[1] != self.input_channels:
            raise ValueError(f"Expected N{self.input_channels}HW input features")
        emb = self.embedding(uv)
        n, _, h, w = emb.shape
        flat = emb.flatten(2).transpose(1, 2)
        if reference_indices is None:
            count = min(self.reference_count, h*w)
            reference_indices = (torch.randperm(h*w, device=uv.device)[:count] if self.training else
                                 torch.linspace(0, h*w-1, count, device=uv.device).round().long())
        if reference_indices.ndim == 1:
            reference_indices = reference_indices.unsqueeze(0).expand(n, -1)
        if reference_indices.ndim != 2 or reference_indices.shape[0] != n:
            raise ValueError("reference_indices must have shape R or N,R")
        reference_indices = reference_indices.to(device=uv.device, dtype=torch.long)
        if reference_valid is None:
            reference_valid = torch.ones_like(reference_indices, dtype=torch.bool)
        elif reference_valid.ndim == 1:
            reference_valid = reference_valid.unsqueeze(0).expand(n, -1)
        if reference_valid.shape != reference_indices.shape:
            raise ValueError("reference_valid must match reference_indices")
        reference_valid = reference_valid.to(device=uv.device, dtype=torch.bool)
        if reference_indices.numel() and (reference_indices.min() < 0 or reference_indices.max() >= h*w):
            raise ValueError("reference index is outside the image")
        refs = flat.gather(1, reference_indices[..., None].expand(-1, -1, flat.shape[-1]))
        logits = self.pair_logits(flat[:, :, None], refs[:, None, :])
        return {"uv_embedding": emb, "relation_logits": logits.reshape(n,h,w,-1),
                "reference_indices": reference_indices, "reference_valid": reference_valid}


@torch.no_grad()
def sample_instance_references(instance_ids):
    """Choose one uniformly random pixel for every image-local instance ID.

    ID zero is treated like every other ID. Batches with different numbers of
    IDs are padded with index zero and marked invalid in ``reference_valid``.
    """
    if instance_ids.ndim != 3:
        raise ValueError("Expected instance_ids with shape N,H,W")
    n, h, w = instance_ids.shape
    flat = instance_ids.reshape(n, -1)
    per_image = []
    for labels in flat:
        _, inverse = torch.unique(labels, sorted=True, return_inverse=True)
        groups = int(inverse.max()) + 1
        scores = torch.rand(labels.numel(), device=labels.device, dtype=torch.float64)
        minima = torch.full((groups,), torch.inf, device=labels.device, dtype=torch.float64)
        minima.scatter_reduce_(0, inverse, scores, reduce="amin", include_self=True)
        selected = torch.nonzero(scores == minima[inverse], as_tuple=False).flatten()
        if selected.numel() != groups:
            raise RuntimeError("Failed to choose exactly one reference pixel per instance ID")
        per_image.append(selected)
    max_refs = max(x.numel() for x in per_image)
    indices = torch.zeros((n, max_refs), dtype=torch.long, device=instance_ids.device)
    valid = torch.zeros((n, max_refs), dtype=torch.bool, device=instance_ids.device)
    for row, refs in enumerate(per_image):
        indices[row, :refs.numel()] = refs
        valid[row, :refs.numel()] = True
    return indices, valid


@torch.no_grad()
def select_candidate_region(model, uv, d_probability, threshold=.5,
                            similarity_threshold=.5, max_groups=64):
    """Candidate-only representative clustering followed by largest 4-connected region.

    Start from the most confident candidate, add the least supported candidate
    until all are represented or max_groups is reached. Assign to the most
    similar representative. Below-threshold pixels get individual singleton IDs;
    they are not forcibly merged when the representative budget is exhausted.
    Color representatives and all area statistics use candidate pixels only.
    """
    if not 0 < similarity_threshold < 1 or max_groups < 1:
        raise ValueError("Invalid grouping settings")
    if d_probability.shape != (uv.shape[0], 1, *uv.shape[-2:]):
        raise ValueError("Expected UV N2HW and D N1HW")
    embeddings = model.embedding(uv).flatten(2).transpose(1, 2)
    candidates = d_probability >= threshold
    result = torch.zeros_like(candidates)
    group_maps = torch.zeros_like(d_probability, dtype=torch.long)
    representative_indices, saturated = [], []
    boundary = float(np.log(similarity_threshold / (1-similarity_threshold)))
    h, w = uv.shape[-2:]
    for batch in range(len(uv)):
        indices = candidates[batch, 0].flatten().nonzero().flatten()
        if not len(indices):
            representative_indices.append([]); saturated.append(False); continue
        points = embeddings[batch, indices]
        seed = int(d_probability[batch, 0].flatten()[indices].argmax())
        chosen = []
        best = torch.full((len(indices),), -torch.inf, device=uv.device)
        assignments = torch.zeros(len(indices), dtype=torch.long, device=uv.device)
        for group in range(min(max_groups, len(indices))):
            chosen.append(seed)
            scores = model.pair_logits(points, points[seed]).float()
            improved = scores > best
            assignments[improved] = group + 1
            best = torch.maximum(best, scores)
            # Representatives always support themselves, even early in training.
            for previous in chosen:
                best[previous] = torch.inf
            least, location = best.min(0)
            if least >= boundary:
                break
            seed = int(location)
        for group, position in enumerate(chosen):
            assignments[position] = group + 1
        unsupported = best < boundary
        missing = int(unsupported.sum())
        assignments[unsupported] = torch.arange(len(chosen)+1, len(chosen)+1+missing, device=uv.device)
        flat_groups = group_maps[batch, 0].flatten()
        flat_groups[indices] = assignments
        labels = group_maps[batch, 0].cpu().numpy()
        largest = np.zeros((h,w), dtype=bool)
        largest.flat[int(indices[0])] = True
        largest_area = 1
        unique, sizes = np.unique(labels, return_counts=True)
        for label, size in zip(unique, sizes):
            if label == 0 or size <= largest_area:
                continue
            count, components, stats, _ = cv2.connectedComponentsWithStats(
                (labels == label).astype(np.uint8), connectivity=4)
            if count > 1:
                component = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
                area = int(stats[component, cv2.CC_STAT_AREA])
                if area > largest_area:
                    largest_area, largest = area, components == component
        result[batch, 0] = torch.from_numpy(largest).to(uv.device)
        representative_indices.append(indices[chosen].tolist())
        saturated.append(missing > 0)
    return {"final_mask": result, "candidate_mask": candidates,
            "color_group_ids": group_maps, "representative_indices": representative_indices,
            "group_budget_exhausted": saturated}


def uv_instance_relation_loss(relation_logits, reference_indices, instance_ids, valid,
                              reference_valid=None):
    """Supervise full-image query/reference pairs by same/different image-local ID."""
    n, height, width, references = relation_logits.shape
    relation_logits = relation_logits.reshape(n, height * width, references)
    labels = instance_ids.long().reshape(n, -1)
    query_labels = labels[:, :, None]
    reference_labels = labels.gather(1, reference_indices.expand(n, -1))[:, None, :]
    query_valid = valid.flatten(1)[:, :, None]
    reference_pixel_valid = valid.flatten(1).gather(1, reference_indices.expand(n, -1))[:, None, :]
    if reference_valid is None:
        reference_valid = torch.ones((n, references), dtype=torch.bool, device=relation_logits.device)
    reference_valid = reference_valid.reshape(n, 1, references).bool()
    eligible = query_valid & reference_pixel_valid & reference_valid
    eligible &= torch.arange(height * width, device=relation_logits.device)[None, :, None].ne(
        reference_indices[:, None, :])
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



@torch.no_grad()
def relation_counts(logits, indices, instance_ids, reference_valid=None):
    """Raw same/different counts, excluding self-pairs; no D candidate filtering."""
    n = len(instance_ids)
    labels = instance_ids.reshape(n, -1)
    if indices.ndim == 1:
        indices = indices.unsqueeze(0).expand(n, -1)
    reference_labels = labels.gather(1, indices)
    same = labels[:, :, None] == reference_labels[:, None, :]
    eligible = torch.arange(labels.shape[1], device=logits.device)[None, :, None] != indices[:, None, :]
    if reference_valid is not None:
        eligible &= reference_valid[:, None, :].bool()
    predicted = logits.reshape_as(same).float() >= 0
    return torch.stack(((same & eligible).sum(), (~same & eligible).sum(),
                        (predicted & same & eligible).sum(), (predicted & ~same & eligible).sum())).double()

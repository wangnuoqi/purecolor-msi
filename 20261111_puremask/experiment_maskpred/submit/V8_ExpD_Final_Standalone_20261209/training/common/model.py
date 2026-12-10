"""V8 relation branches and frozen learned-gate model."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

V6_B_ARCHITECTURE = "v6_b_uv_multiscale_1_3_v3"
V7_C_ARCHITECTURE = "v7_c_uv_1x1_bilateral_v1"
ARCHITECTURE = "v8_a_v6b_v7c_frozen_learned_gate_v1"


class UVResidualMLP(nn.Module):
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64,
                 input_channels=2):
        super().__init__()
        self.reference_count = reference_count
        self.input_channels = input_channels
        self.embedding = nn.Sequential(nn.Conv2d(input_channels, embedding_dim, 1), nn.ReLU())
        self.pair = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def pair_logits(self, query, reference):
        query, reference = torch.broadcast_tensors(query, reference)
        return self.pair(torch.cat(((query - reference).abs(), query * reference,
                                    (query + reference) * .5), dim=-1)).squeeze(-1)


    def forward(self, uv, reference_indices, reference_uv=None):
        features = self.embedding(uv).flatten(2).transpose(1, 2)
        if reference_uv is None:
            gather_indices = reference_indices[..., None].expand(-1, -1, features.shape[-1])
            references = features.gather(1, gather_indices)
        else:
            if reference_uv.ndim != 3 or reference_uv.shape[:2] != reference_indices.shape:
                raise ValueError("reference_uv must have shape N,R,C matching reference_indices")
            reference_count = reference_uv.shape[1]
            isolated_uv = reference_uv.reshape(-1, reference_uv.shape[-1], 1, 1)
            references = self.embedding(isolated_uv).reshape(
                uv.shape[0], reference_count, -1)
        logits = self.pair_logits(features[:, :, None], references[:, None, :])
        return logits.reshape(uv.shape[0], *uv.shape[-2:], reference_indices.shape[1])


class MultiScaleUVEmbedding(nn.Module):
    def __init__(self, embedding_dim, input_channels=2):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(input_channels, embedding_dim, 1), nn.ReLU())
        self.local = nn.Sequential(nn.Conv2d(input_channels, embedding_dim, 3, padding=1), nn.ReLU())
        self.fuse = nn.Sequential(nn.Conv2d(embedding_dim * 2, embedding_dim, 1), nn.ReLU())

    def forward(self, uv):
        return self.fuse(torch.cat((self.center(uv), self.local(uv)), dim=1))


class ContextUVRelation(UVResidualMLP):
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64,
                 input_channels=2):
        super().__init__(embedding_dim, hidden, reference_count, input_channels)
        self.embedding = MultiScaleUVEmbedding(embedding_dim, input_channels)


class UVRelation(UVResidualMLP):
    pass


class FrozenGateRelation(nn.Module):
    """Keep the selected branches frozen and learn a pairwise normalized gate."""

    def __init__(self, embedding_dim=8, hidden=32, reference_count=64):
        super().__init__()
        self.b_branch = ContextUVRelation(embedding_dim, hidden, reference_count)
        self.c_branch = UVRelation(embedding_dim, hidden, reference_count)
        self.gate = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        for branch in (self.b_branch, self.c_branch):
            for parameter in branch.parameters():
                parameter.requires_grad_(False)

    def forward(self, inputs, reference_indices, reference_valid=None,
                reference_uv_views=None):
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
            raise ValueError("Expected (raw_uv, bilateral_uv) inputs")
        raw_uv, bilateral_uv = inputs
        if raw_uv.shape != bilateral_uv.shape:
            raise ValueError("Raw and bilateral UV feature tensors must match")
        if reference_indices.ndim == 1:
            reference_indices = reference_indices[None].expand(raw_uv.shape[0], -1)
        reference_indices = reference_indices.to(device=raw_uv.device, dtype=torch.long)
        with torch.no_grad():
            if reference_uv_views is None:
                b_embedding = self.b_branch.embedding(raw_uv)
                c_embedding = self.c_branch.embedding(bilateral_uv)
                b_flat = b_embedding.flatten(2).transpose(1, 2)
                c_flat = c_embedding.flatten(2).transpose(1, 2)
                b_indices = reference_indices[..., None].expand(-1, -1, b_flat.shape[-1])
                c_indices = reference_indices[..., None].expand(-1, -1, c_flat.shape[-1])
                b_refs = b_flat.gather(1, b_indices)
                c_refs = c_flat.gather(1, c_indices)
                b_logits = self.b_branch.pair_logits(b_flat[:, :, None], b_refs[:, None, :])
                c_logits = self.c_branch.pair_logits(c_flat[:, :, None], c_refs[:, None, :])
            else:
                if len(reference_uv_views) != 2:
                    raise ValueError("Expected raw and bilateral reference UV views")
                b_logits = self.b_branch(raw_uv, reference_indices, reference_uv_views[0])
                c_logits = self.c_branch(bilateral_uv, reference_indices, reference_uv_views[1])
            branch_logits = torch.stack((b_logits, c_logits), dim=-1)
        gate_weights = self.gate(branch_logits).softmax(dim=-1)
        fused_logits = (gate_weights * branch_logits).sum(dim=-1)
        output_shape = (*raw_uv.shape[:1], *raw_uv.shape[-2:], reference_indices.shape[1])
        return {
            "b_relation_logits": branch_logits[..., 0].reshape(output_shape),
            "c_relation_logits": branch_logits[..., 1].reshape(output_shape),
            "fused_relation_logits": fused_logits.reshape(output_shape),
            "relation_logits": fused_logits.reshape(output_shape),
            "gate_weights": gate_weights.reshape(*output_shape, 2),
            "reference_indices": reference_indices,
            "reference_valid": reference_valid,
        }

    def load_pretrained_branches(self, b_checkpoint, c_checkpoint):
        self.b_branch.load_state_dict(b_checkpoint["uv_model"], strict=True)
        self.c_branch.load_state_dict(c_checkpoint["uv_model"], strict=True)


def load_branch_checkpoints(b_path, c_path, map_location="cpu", *, retrained=False):
    b_checkpoint = torch.load(b_path, map_location=map_location, weights_only=False)
    c_checkpoint = torch.load(c_path, map_location=map_location, weights_only=False)
    expected = ((b_checkpoint, V6_B_ARCHITECTURE, ("exp-b",), 50, b_path),
                (c_checkpoint, V7_C_ARCHITECTURE, ("exp-c",), 98, c_path))
    if retrained:
        expected = ((b_checkpoint, V6_B_ARCHITECTURE,
                     ("exp-a-b", "exp-c-b", "exp-d-b"), None, b_path),
                    (c_checkpoint, V7_C_ARCHITECTURE,
                     ("exp-a-c", "exp-c-c", "exp-d-c"), None, c_path))
    for checkpoint, architecture, experiments, epoch, path in expected:
        if (checkpoint.get("architecture") != architecture or
                checkpoint.get("experiment") not in experiments or
                (epoch is not None and checkpoint.get("epoch") != epoch)):
            raise ValueError(f"Unexpected selected branch checkpoint: {path}")
    for key in ("embedding_dim", "hidden"):
        if b_checkpoint["config"][key] != c_checkpoint["config"][key]:
            raise ValueError(f"Branch checkpoint {key} values do not match")
    return b_checkpoint, c_checkpoint


def pixel_uv(rgb, color_space="srgb"):
    if color_space != "srgb":
        raise ValueError(f"Unsupported UV color space: {color_space}")
    x = rgb.float()
    linear = torch.where(x <= .04045, x / 12.92,
                         ((x + .055) / 1.055).clamp_min(0).pow(2.4))
    log = (linear + 1e-9).log()
    uv = torch.cat((log[:, :1] - log[:, 1:2],
                    log[:, 2:3] - log[:, 1:2]), dim=1)
    return uv.masked_fill(~torch.isfinite(uv), 0)


@torch.no_grad()
def sample_instance_references(instance_ids, *rgb_views):
    if instance_ids.ndim != 3:
        raise ValueError("Expected instance_ids with shape N,H,W")
    batch, height, width = instance_ids.shape
    for view in rgb_views:
        if view.ndim != 4 or view.shape[0] != batch or view.shape[1] != 3 or view.shape[2:] != (height, width):
            raise ValueError("Each RGB view must have shape N,3,H,W matching instance_ids")

    references = []
    reference_means = [[] for _ in rgb_views]
    pixel_count = height * width
    y_coordinates = torch.arange(height, device=instance_ids.device).repeat_interleave(width)
    x_coordinates = torch.arange(width, device=instance_ids.device).repeat(height)
    offsets = torch.tensor(
        [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)],
        device=instance_ids.device,
        dtype=torch.long,
    )

    for batch_index, image_ids in enumerate(instance_ids):
        labels = image_ids.reshape(-1).long()
        unique_ids, inverse = torch.unique(labels, sorted=True, return_inverse=True)
        group_count = unique_ids.numel()
        group_indices = torch.arange(group_count, device=instance_ids.device)
        counts = torch.zeros(group_count, dtype=torch.float64, device=instance_ids.device)
        y_sums = torch.zeros_like(counts)
        x_sums = torch.zeros_like(counts)
        counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.float64))
        y_sums.scatter_add_(0, inverse, y_coordinates.to(torch.float64))
        x_sums.scatter_add_(0, inverse, x_coordinates.to(torch.float64))
        center_y = y_sums / counts
        center_x = x_sums / counts
        distances = ((y_coordinates - center_y[inverse]) ** 2 +
                     (x_coordinates - center_x[inverse]) ** 2)
        nearest_distance = torch.full(
            (group_count,), torch.inf, dtype=distances.dtype, device=instance_ids.device)
        nearest_distance.scatter_reduce_(
            0, inverse, distances, reduce="amin", include_self=True)
        candidates = torch.where(
            distances == nearest_distance[inverse],
            torch.arange(pixel_count, device=instance_ids.device),
            torch.full((pixel_count,), pixel_count, device=instance_ids.device),
        )
        selected = torch.full(
            (group_count,), pixel_count, dtype=torch.long, device=instance_ids.device)
        selected.scatter_reduce_(0, inverse, candidates, reduce="amin", include_self=True)
        references.append(selected)

        patch_y = y_coordinates[selected, None] + offsets[None, :, 0]
        patch_x = x_coordinates[selected, None] + offsets[None, :, 1]
        in_bounds = ((patch_y >= 0) & (patch_y < height) &
                     (patch_x >= 0) & (patch_x < width))
        patch_y = patch_y.clamp(0, height - 1)
        patch_x = patch_x.clamp(0, width - 1)
        patch_indices = patch_y * width + patch_x
        same_instance = labels[patch_indices] == unique_ids[:, None]
        patch_valid = in_bounds & same_instance
        patch_weights = patch_valid.to(torch.float32)
        patch_counts = patch_weights.sum(dim=1, keepdim=True).clamp_min(1)
        for view_index, view in enumerate(rgb_views):
            pixels = view[batch_index].permute(1, 2, 0).reshape(pixel_count, 3)
            patch_rgb = pixels[patch_indices]
            means = (patch_rgb * patch_weights[..., None]).sum(dim=1) / patch_counts
            reference_means[view_index].append(means)

    count = max(row.numel() for row in references)
    indices = torch.zeros((batch, count), dtype=torch.long,
                          device=instance_ids.device)
    valid = torch.zeros((batch, count), dtype=torch.bool,
                        device=instance_ids.device)
    for row, selected in enumerate(references):
        indices[row, :selected.numel()] = selected
        valid[row, :selected.numel()] = True
    padded_means = []
    for view_means in reference_means:
        means = torch.zeros((batch, count, 3), dtype=view_means[0].dtype,
                            device=instance_ids.device)
        for row, selected_means in enumerate(view_means):
            means[row, :selected_means.shape[0]] = selected_means
        padded_means.append(means)
    return indices, valid, tuple(padded_means)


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


@torch.no_grad()
def relation_counts(logits, reference_indices, instance_ids, reference_valid=None):
    batch = len(instance_ids)
    labels = instance_ids.reshape(batch, -1)
    if reference_indices.ndim == 1:
        reference_indices = reference_indices[None].expand(batch, -1)
    same = labels[:, :, None] == labels.gather(1, reference_indices)[:, None, :]
    eligible = torch.arange(labels.shape[1], device=logits.device)[None, :, None] != reference_indices[:, None, :]
    if reference_valid is not None:
        eligible = eligible & reference_valid[:, None, :].bool()
    predicted = logits.reshape_as(same).float() >= 0
    return torch.stack(((same & eligible).sum(), (~same & eligible).sum(),
                        (predicted & same & eligible).sum(),
                        (predicted & ~same & eligible).sum())).double()

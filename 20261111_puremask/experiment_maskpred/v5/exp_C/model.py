"""Exp-C: contextual color features and spatial region predictions."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from torch import nn
from torch.nn import functional as F


def srgb_features(rgb: torch.Tensor) -> torch.Tensor:
    """RGB is already gamma-encoded sRGB in [0, 1]."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected N,3,H,W sRGB image")
    x = rgb.float()
    linear = torch.where(x <= 0.04045, x / 12.92,
                         ((x + 0.055) / 1.055).clamp_min(0).pow(2.4))
    log = (linear + 1e-6).log()
    uv = torch.cat((log[:, 0:1] - log[:, 1:2],
                    log[:, 2:3] - log[:, 1:2]), 1).clamp(-8, 8) / 4
    brightness = linear.mean(dim=1, keepdim=True)
    return torch.cat((x, uv, brightness), 1)


def block(first: int, last: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(first, last, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(last, last, 3, padding=1), nn.ReLU(inplace=True))


class RegionColorNet(nn.Module):
    def __init__(self, embedding_dim: int = 16):
        super().__init__()
        self.enc0 = block(6, 32)
        self.enc1 = block(32, 64)
        self.enc2 = block(64, 96)
        self.enc3 = block(96, 128)
        self.dec2 = block(128 + 96, 96)
        self.dec1 = block(96 + 64, 64)
        self.dec0 = block(64 + 32, 32)
        self.embedding = nn.Conv2d(32, embedding_dim, 1)
        self.interior = nn.Conv2d(32, 1, 1)
        self.edge = nn.Sequential(nn.Conv2d(32 * 3, 32, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(32, 1, 1))
        self.pair = nn.Sequential(nn.Linear(embedding_dim * 3, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def pair_logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = torch.broadcast_tensors(a, b)
        return self.pair(torch.cat(((a - b).abs(), a * b, (a + b) * .5), -1)).squeeze(-1)

    def forward(self, rgb: torch.Tensor, ids: torch.Tensor | None = None,
                relation_enabled: bool = True, edge_threshold: float = .5,
                min_region_area: int = 3) -> dict[str, torch.Tensor]:
        x0 = self.enc0(srgb_features(rgb))
        x1 = self.enc1(F.avg_pool2d(x0, 2))
        x2 = self.enc2(F.avg_pool2d(x1, 2))
        x3 = self.enc3(F.avg_pool2d(x2, 2))
        up = lambda x, size: F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        y2 = self.dec2(torch.cat((up(x3, x2.shape[-2:]), x2), 1))
        y1 = self.dec1(torch.cat((up(y2, x1.shape[-2:]), x1), 1))
        y0 = self.dec0(torch.cat((up(y1, x0.shape[-2:]), x0), 1))
        emb = F.normalize(self.embedding(y0), dim=1, eps=1e-6)
        horizontal = self._edge_logits(y0[:, :, :, :-1], y0[:, :, :, 1:])
        vertical = self._edge_logits(y0[:, :, :-1, :], y0[:, :, 1:, :])
        output = {"embedding": emb, "horizontal": horizontal,
                  "vertical": vertical, "interior": self.interior(y0)[:, 0]}
        if ids is not None:
            output["local_loss"] = local_loss(output, ids)
            if relation_enabled:
                output["relation_loss"] = region_relation_loss(
                    self, output, ids, edge_threshold, min_region_area)
            else:
                output["relation_loss"] = self.pair_logits(
                    emb[:, :, 0, 0], emb[:, :, 0, 0]).sum() * 0
        return output

    def _edge_logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.edge(torch.cat(((a - b).abs(), a * b, (a + b) * .5), 1))[:, 0]


def targets(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    horizontal = ids[:, :, :-1] == ids[:, :, 1:]
    vertical = ids[:, :-1, :] == ids[:, 1:, :]
    padded = F.pad(ids[:, None].float(), (1, 1, 1, 1), mode="replicate")[:, 0]
    interior = torch.ones_like(ids, dtype=torch.bool)
    for dy in range(3):
        for dx in range(3):
            interior &= ids == padded[:, dy:dy + ids.shape[1], dx:dx + ids.shape[2]]
    return horizontal, vertical, interior


def balanced_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    positive, negative = target.bool(), ~target.bool()
    parts = [loss[mask].mean() for mask in (positive, negative) if mask.any()]
    return torch.stack(parts).mean()


def local_loss(output: dict[str, torch.Tensor], ids: torch.Tensor) -> torch.Tensor:
    h, v, interior = targets(ids)
    return (balanced_bce(output["horizontal"], h) +
            balanced_bce(output["vertical"], v)) * .5 + \
        .25 * balanced_bce(output["interior"], interior)


def predict_regions(horizontal: np.ndarray, vertical: np.ndarray,
                    threshold: float = .5) -> np.ndarray:
    """Four-neighbor components from exactly the edges used by training."""
    height, width = horizontal.shape[0], horizontal.shape[1] + 1
    if vertical.shape != (height - 1, width):
        raise ValueError("Incompatible edge maps")
    parent = np.arange(height * width)

    def root(point):
        while parent[point] != point:
            parent[point] = parent[parent[point]]
            point = parent[point]
        return point

    for y in range(height):
        for x in range(width):
            point = y * width + x
            if x + 1 < width and horizontal[y, x] >= threshold:
                parent[root(point)] = root(point + 1)
            if y + 1 < height and vertical[y, x] >= threshold:
                parent[root(point)] = root(point + width)
    _, inverse = np.unique([root(i) for i in range(height * width)], return_inverse=True)
    return (inverse.reshape(height, width) + 1).astype(np.int32)


def region_features(embedding: torch.Tensor, regions: np.ndarray,
                    min_area: int = 3) -> tuple[torch.Tensor, np.ndarray]:
    labels, counts = np.unique(regions, return_counts=True)
    kept = labels[counts >= min_area]
    flat = embedding.flatten(1).transpose(0, 1)
    index = torch.as_tensor(regions.ravel(), device=embedding.device)
    means = [flat[index == int(label)].mean(0) for label in kept]
    if not means:
        return flat.new_empty((0, flat.shape[1])), kept
    return F.normalize(torch.stack(means), dim=1, eps=1e-6), kept


def region_relation_loss(model: RegionColorNet, output: dict[str, torch.Tensor],
                         ids: torch.Tensor, edge_threshold: float = .5,
                         min_area: int = 3, purity: float = .9) -> torch.Tensor:
    terms = []
    for batch in range(len(ids)):
        regions = predict_regions(output["horizontal"][batch].detach().sigmoid().cpu().numpy(),
                                  output["vertical"][batch].detach().sigmoid().cpu().numpy(),
                                  edge_threshold)
        features, labels = region_features(output["embedding"][batch], regions, min_area)
        if len(labels) < 2:
            continue
        truth = ids[batch].detach().cpu().numpy()
        majorities, good = [], []
        for label in labels:
            values, counts = np.unique(truth[regions == label], return_counts=True)
            winner = counts.argmax()
            majorities.append(values[winner])
            good.append(counts[winner] / counts.sum() >= purity)
        majorities = np.asarray(majorities)
        good = np.asarray(good)
        pair_indices = np.stack(np.triu_indices(len(labels), 1), 1)
        pair_indices = pair_indices[good[pair_indices].all(1)]
        if not len(pair_indices):
            continue
        positive_sum = features.new_zeros(())
        negative_sum = features.new_zeros(())
        positive_count = negative_count = 0
        for start in range(0, len(pair_indices), 4096):
            chunk = pair_indices[start:start + 4096]
            index = torch.as_tensor(chunk, device=features.device)
            same = torch.as_tensor(majorities[chunk[:, 0]] == majorities[chunk[:, 1]],
                                   device=features.device)
            logits = model.pair_logits(features[index[:, 0]], features[index[:, 1]])
            errors = F.binary_cross_entropy_with_logits(logits.float(), same.float(), reduction="none")
            positive_sum = positive_sum + errors[same].sum()
            negative_sum = negative_sum + errors[~same].sum()
            positive_count += int(same.sum())
            negative_count += int((~same).sum())
        classes = []
        if positive_count:
            classes.append(positive_sum / positive_count)
        if negative_count:
            classes.append(negative_sum / negative_count)
        terms.append(torch.stack(classes).mean())
    if terms:
        return torch.stack(terms).mean()
    probe = output["embedding"][:, :, 0, 0]
    return model.pair_logits(probe, probe).sum() * 0


@torch.no_grad()
def predict_color_groups(model: RegionColorNet, output: dict[str, torch.Tensor],
                         edge_threshold: float = .5, same_threshold: float = .5,
                         min_area: int = 3) -> tuple[np.ndarray, np.ndarray]:
    regions = predict_regions(output["horizontal"][0].sigmoid().cpu().numpy(),
                              output["vertical"][0].sigmoid().cpu().numpy(), edge_threshold)
    features, labels = region_features(output["embedding"][0], regions, min_area)
    groups = np.zeros_like(regions)
    if len(labels) == 1:
        groups[regions == labels[0]] = 1
    elif len(labels) > 1:
        probabilities = np.empty((len(labels), len(labels)), dtype=np.float32)
        for start in range(0, len(labels), 64):
            scores = model.pair_logits(features[start:start + 64, None], features[None])
            probabilities[start:start + 64] = scores.sigmoid().cpu().numpy()
        distances = (1 - (probabilities + probabilities.T) * .5).clip(0, 1)
        np.fill_diagonal(distances, 0)
        tree = linkage(squareform(distances, checks=False), method="average")
        cluster = fcluster(tree, t=1 - same_threshold, criterion="distance")
        for label, color in zip(labels, cluster):
            groups[regions == label] = int(color)
    return groups, regions


def clean_large_regions(groups: np.ndarray, min_fraction: float = .1,
                        kernel_size: int = 3, *,
                        opening_kernel: np.ndarray | None = None,
                        dilation_kernel: np.ndarray | None = None) -> np.ndarray:
    """Remove narrow bridges and protrusions from large connected color areas."""
    if kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError("kernel_size must be a positive odd number")
    result = np.zeros_like(groups, dtype=np.int32)
    kernel = opening_kernel
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    minimum = int(np.ceil(groups.size * min_fraction))
    next_id = 0
    for group in np.unique(groups):
        if group == 0:
            continue
        _, pieces = cv2.connectedComponents((groups == group).astype(np.uint8), connectivity=4)
        for piece in range(1, int(pieces.max()) + 1):
            mask = (pieces == piece).astype(np.uint8)
            if mask.sum() < minimum:
                continue
            if dilation_kernel is None:
                opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            else:
                eroded = cv2.erode(mask, kernel)
                opened = cv2.dilate(eroded, dilation_kernel)
            count, cleaned = cv2.connectedComponents(opened, connectivity=4)
            for component in range(1, count):
                support = cleaned == component
                if support.sum() >= minimum:
                    next_id += 1
                    result[support] = next_id
    return result

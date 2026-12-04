"""One global relation interaction with raw UV and shared RGB validity."""
import torch
from torch import nn
from torch.nn import functional as F
from .features import display_rgb_to_linear


class ColorRelations(nn.Module):
    def __init__(self, channels, anchors=64, hidden=8, mass_fraction_threshold=0.0):
        super().__init__()
        self.anchors = anchors
        self.mass_fraction_threshold = mass_fraction_threshold
        self.project = nn.Conv2d(channels, hidden, 1)
        self.rgb_compare = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1))
        self.uv_compare = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
        # Shared scorer: appearance, UV mean/spread, valid area fraction.
        self.selector = nn.Sequential(nn.Linear(channels + 5, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, features, rgb, valid, color_space):
        # Keep the relation geometry and its small MLPs in FP32.  The
        # relation branch forms all-pixel/anchor differences; under AMP these
        # differences can overflow before a later .float() conversion.
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            features = features.float()
            safe = rgb.float().masked_fill(~valid, 0)
            linear = display_rgb_to_linear(safe) if color_space != 'linear_rgb' else safe
            log = linear.clamp_min(1e-6).log()
            uv = torch.cat((log[:, 0:1]-log[:, 1:2], log[:, 2:3]-log[:, 1:2]), 1)
            uv = uv.masked_fill(~valid, 0).flatten(2).transpose(1, 2)
            n, _, height, width = features.shape
            count = height * width
            # Fixed global grid, exact pixels (no mixing UV across a pooling cell).
            indices = torch.linspace(0, count-1, min(self.anchors, count), device=features.device).round().long()
            f = self.project(features).flatten(2).transpose(1, 2)
            diff = (f[:, :, None, :] - f[:, None, indices, :]).abs()
            uv_diff = (uv[:, :, None, :] - uv[:, None, indices, :]).abs()
            rgb_logits = self.rgb_compare(diff).squeeze(-1)
            uv_logits = self.uv_compare(uv_diff).squeeze(-1)
            probability = rgb_logits.sigmoid() * uv_logits.sigmoid()
            logits = torch.logit(probability.clamp(1e-6, 1-1e-6))
            flat_valid = valid.flatten(1)
            anchor_valid = flat_valid[:, indices]
            pair_valid = flat_valid[:, :, None] & anchor_valid[:, None, :]
            candidates = probability * pair_valid
            mass = candidates.sum(1)
            valid_count = flat_valid.sum(1, keepdim=True).clamp_min(1)
            mass_fraction = mass / valid_count
            keep = anchor_valid & (mass_fraction >= self.mass_fraction_threshold)
            fallback = mass.argmax(dim=1)
            has_valid = anchor_valid.any(dim=1)
            keep[torch.arange(n, device=keep.device), fallback] |= has_valid
            safe_mass = mass.clamp_min(1e-6)
            pooling = (candidates / safe_mass[:, None, :]) * keep[:, None, :]
            appearance = features.flatten(2).transpose(1, 2)
            mean_features = torch.bmm(pooling.transpose(1, 2), appearance)
            mean_uv = torch.bmm(pooling.transpose(1, 2), uv)
            var_uv = (torch.bmm(pooling.transpose(1, 2), uv.square()) - mean_uv.square()).clamp_min(0)
            area = mass / flat_valid.sum(1, keepdim=True).clamp_min(1)
            summary = torch.cat((mean_features, mean_uv, var_uv, area[:, :, None]), -1)
            scores = self.selector(summary).squeeze(-1)
            scores = scores.masked_fill(~keep, -1e4)
            soft = scores.softmax(-1)
            chosen = F.one_hot(scores.argmax(-1), scores.shape[-1]).float()
            selection = chosen - soft.detach() + soft if self.training else chosen
            selected = ((candidates * keep[:, None, :]) * selection[:, None, :]).sum(-1)
            max_probability = selected.reshape(n, 1, height, width)
            return {'max_logits': torch.logit(max_probability.clamp(1e-6, 1-1e-6)),
                    'max_probability': max_probability,
                    'candidate_masks': (candidates * keep[:, None, :]).transpose(1, 2).reshape(n, -1, height, width),
                    'candidate_areas': mass, 'candidate_scores': scores,
                    'selection_weights': selection,
                    'relation_logits': logits, 'rgb_relation_logits': rgb_logits,
                    'uv_relation_logits': uv_logits, 'relation_indices': indices}


class UVDifferenceFusion(nn.Module):
    """Use learned UV differences to modulate an RGB probability map."""
    def __init__(self, hidden=16, pair_samples=64):
        super().__init__()
        self.pair_samples = pair_samples
        self.compare = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, uv, rgb_probability, valid):
        n, _, height, width = uv.shape
        with torch.autocast(device_type=uv.device.type, enabled=False):
            uv = uv.float()
            weights = rgb_probability.float() * valid.float()
            prototype = ((uv * weights).sum((2, 3), keepdim=True)
                         / weights.sum((2, 3), keepdim=True).clamp_min(1e-6))
            pixel_diff = (uv - prototype).abs().permute(0, 2, 3, 1)
            uv_logits = self.compare(pixel_diff).permute(0, 3, 1, 2)

            flat_uv = uv.flatten(2).transpose(1, 2)
            flat_valid = valid.flatten(1)
            pair_indices = torch.zeros(n, self.pair_samples, dtype=torch.long, device=uv.device)
            pair_mask = torch.zeros(n, self.pair_samples, dtype=torch.bool, device=uv.device)
            for batch_index in range(n):
                indices = flat_valid[batch_index].nonzero(as_tuple=False).flatten()
                count = min(indices.numel(), self.pair_samples)
                if count:
                    positions = torch.linspace(0, indices.numel() - 1, count,
                                               device=uv.device).round().long()
                    pair_indices[batch_index, :count] = indices[positions]
                    pair_mask[batch_index, :count] = True
            sampled = flat_uv.gather(1, pair_indices.unsqueeze(-1).expand(-1, -1, 2))
            pair_diff = (sampled[:, :, None] - sampled[:, None, :]).abs()
            pair_logits = self.compare(pair_diff).squeeze(-1)
        uv_probability = uv_logits.sigmoid() * valid.float()
        fused_probability = rgb_probability.float() * uv_probability
        return {
            'uv_logits': uv_logits,
            'uv_probability': uv_probability,
            'rgb_probability': rgb_probability,
            'max_probability': fused_probability,
            'max_logits': torch.logit(fused_probability.clamp(1e-6, 1 - 1e-6)),
            'uv_pair_logits': pair_logits,
            'uv_pair_indices': pair_indices,
            'uv_pair_valid': pair_mask,
        }


def uv_instance_relation_loss(pair_logits, pair_indices, pair_valid, instance_ids):
    """Teach UV-difference scores same-instance and different-instance affinity."""
    labels = instance_ids.flatten(1).long().gather(1, pair_indices)
    eligible = pair_valid[:, :, None] & pair_valid[:, None, :]
    eligible &= (labels[:, :, None] > 0) & (labels[:, None, :] > 0)
    eligible &= ~torch.eye(pair_logits.shape[1], device=pair_logits.device, dtype=torch.bool)[None]
    same = eligible & labels[:, :, None].eq(labels[:, None, :])
    different = eligible & labels[:, :, None].ne(labels[:, None, :])
    terms = F.binary_cross_entropy_with_logits(
        pair_logits.float(), same.float(), reduction='none')
    image_losses = []
    for index in range(pair_logits.shape[0]):
        classes = []
        for mask in (same[index], different[index]):
            if mask.any():
                classes.append(terms[index][mask].mean())
        if classes:
            image_losses.append(torch.stack(classes).mean())
    return torch.stack(image_losses).mean() if image_losses else pair_logits.sum() * 0


def _relation_targets(indices, target, valid, instance_ids=None):
    """Supervise same-instance pairs, including non-winning color regions."""
    if instance_ids is None:
        truth = target.flatten(1).long()
        same = truth[:, :, None].bool() & truth[:, None, indices].bool()
        different = truth[:, :, None] ^ truth[:, None, indices]
    else:
        labels = instance_ids.flatten(1).long()
        same = (labels[:, :, None] > 0) & (labels[:, None, indices] > 0) & (labels[:, :, None] == labels[:, None, indices])
        different = (labels[:, :, None] > 0) & (labels[:, None, indices] > 0) & (labels[:, :, None] != labels[:, None, indices])
    keep = valid.flatten(1)
    eligible = keep[:, :, None] & keep[:, None, indices]
    eligible &= torch.arange(keep.shape[1], device=indices.device)[:, None] != indices[None, :]
    positive = eligible & same
    negative = eligible & different
    return positive, positive, negative, keep.any(1)


def relation_loss(logits, indices, target, valid, instance_ids=None):
    """Balanced per-image positive/negative BCE, ignore outside/outside and self."""
    _, positive, negative, eligible_images = _relation_targets(indices, target, valid, instance_ids)
    truth = positive
    terms = F.binary_cross_entropy_with_logits(logits.float(), truth.float(), reduction='none')
    total = logits.float().sum((1, 2)) * 0
    classes = torch.zeros_like(total)
    for mask in (positive, negative):
        counts = mask.sum((1, 2))
        total = total + (terms * mask).sum((1, 2)) / counts.clamp_min(1)
        classes = classes + (counts > 0).float()
    if not eligible_images.any():
        return total.sum() * 0
    return (total / classes.clamp_min(1))[eligible_images].mean()


RELATION_STAT_FIELDS = ('positive_pair_count', 'negative_pair_count',
                        'positive_probability_sum', 'negative_probability_sum',
                        'positive_reject_count', 'negative_pass_count')


@torch.no_grad()
def relation_statistics(logits, indices, target, valid, instance_ids=None):
    """Pair-weighted diagnostics at p=0.5; empty classes have zero totals."""
    _, positive, negative, _ = _relation_targets(indices, target, valid, instance_ids)
    probability = logits.detach().float().sigmoid()
    totals = torch.stack((positive.sum(), negative.sum(),
                          (probability * positive).sum(), (probability * negative).sum(),
                          ((logits < 0) & positive).sum(), ((logits >= 0) & negative).sum()))
    # One device-to-host transfer for all six counters.
    return dict(zip(RELATION_STAT_FIELDS, totals.cpu().tolist()))

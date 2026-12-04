"""Shared valid-region supervision and image-macro evaluation."""
import torch
from torch.nn import functional as F


def masked_loss(logits, target, valid):
    w = valid.float()
    counts = w.sum((1, 2, 3))
    eligible = counts > 0
    if not eligible.any():
        return logits.sum() * 0
    bce = (F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none') * w).sum((1, 2, 3)) / counts.clamp_min(1)
    p = logits.float().sigmoid()
    inter = (p * target * w).sum((1, 2, 3))
    denom = ((p + target) * w).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1e-6) / (denom + 1e-6)
    return (bce + dice)[eligible].mean()


def positive_only_mask_loss(logits, target, valid):
    """Use the winner GT only as confirmed-positive evidence for the all-pure head."""
    positive = (target > 0.5) & valid.bool()
    if not positive.any():
        return logits.sum() * 0
    return F.softplus(-logits.float())[positive].mean()


def group_compactness_loss(assignments, target, valid):
    """Encourage GT winner pixels to share a candidate slot, using only its mask."""
    positive = ((target > 0.5) & valid.bool()).float()
    counts = positive.sum((2, 3)).squeeze(1)
    eligible = counts > 0
    if not eligible.any():
        return assignments.sum() * 0
    means = (assignments.float() * positive).sum((2, 3)) / counts.clamp_min(1).unsqueeze(1)
    concentration = means.square().sum(1)
    return (1 - concentration[eligible]).mean()


def exp_c_loss(outputs, target, valid, pure_aux_weight=0.5, group_compact_weight=0.05):
    """Train pure candidates and selected-largest mask from the winner GT alone."""
    max_mask = masked_loss(outputs['max_logits'], target, valid)
    pure_positive = positive_only_mask_loss(outputs['pure_logits'], target, valid)
    compactness = group_compactness_loss(
        outputs['candidate_assignments'], target, valid)
    total = max_mask + pure_aux_weight * pure_positive + group_compact_weight * compactness
    return total, {
        'max_mask': max_mask,
        'pure_positive': pure_positive,
        'group_compactness': compactness,
    }


class Metrics:
    def __init__(self):
        self.iou_sum = self.area_sum = self.precision_sum = self.recall_sum = 0.
        self.count = self.skipped = 0

    def update(self, logits, target, valid, threshold=.5):
        pred = logits.sigmoid() >= threshold
        truth = target > .5
        valid = valid.bool()
        n = valid.sum((1, 2, 3))
        inter = (pred & truth & valid).sum((1, 2, 3)).double()
        pred_count = (pred & valid).sum((1, 2, 3)).double()
        truth_count = (truth & valid).sum((1, 2, 3)).double()
        union = ((pred | truth) & valid).sum((1, 2, 3))
        iou = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(inter))
        precision = torch.where(pred_count > 0, inter / pred_count.clamp_min(1),
                                torch.where(truth_count == 0, torch.ones_like(inter), torch.zeros_like(inter)))
        recall = torch.where(truth_count > 0, inter / truth_count.clamp_min(1),
                             torch.where(pred_count == 0, torch.ones_like(inter), torch.zeros_like(inter)))
        area = ((pred & valid).sum((1, 2, 3)) - (truth & valid).sum((1, 2, 3))).abs().double() / n.clamp_min(1)
        keep = n > 0
        self.iou_sum += iou[keep].sum().item()
        self.precision_sum += precision[keep].sum().item()
        self.recall_sum += recall[keep].sum().item()
        self.area_sum += area[keep].sum().item() * 100
        self.count += keep.sum().item()
        self.skipped += (~keep).sum().item()

    def compute(self):
        return {'iou': self.iou_sum / self.count if self.count else None,
                'precision': self.precision_sum / self.count if self.count else None,
                'recall': self.recall_sum / self.count if self.count else None,
                'area_mae_pp': self.area_sum / self.count if self.count else None,
                'count': self.count, 'skipped': self.skipped}

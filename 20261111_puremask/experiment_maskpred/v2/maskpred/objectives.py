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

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


def selector_area_loss(outputs, target, valid):
    """Select the candidate with the greatest overlap with the largest-region GT."""
    candidates = outputs['candidate_masks'].float()
    truth = (target.float() * valid.float())
    overlap = (candidates * truth).sum((2, 3))
    denom = candidates.sum((2, 3)) + truth.sum((2, 3)) - overlap
    iou = overlap / denom.clamp_min(1e-6)
    eligible = truth.sum((1, 2, 3)) > 0
    scores = outputs['candidate_scores']
    # Selector scores are one categorical logit vector per image. Keep the
    # target explicitly one-dimensional so CrossEntropyLoss cannot interpret
    # it as a class-probability matrix.
    scores = scores.reshape(scores.shape[0], -1)
    labels = iou.detach().argmax(dim=1).long().reshape(-1)
    if not eligible.any():
        return scores.sum() * 0
    return F.cross_entropy(scores[eligible], labels[eligible])


def positive_only_mask_loss(logits, target, valid):
    """Use the winner GT only as confirmed-positive evidence for the all-pure head."""
    positive = (target > 0.5) & valid.bool()
    if not positive.any():
        return logits.sum() * 0
    return F.softplus(-logits.float())[positive].mean()


def instance_presence_loss(logits, instance_ids, valid):
    """Supervise a branch against the union of all annotated color regions."""
    union = (instance_ids > 0).unsqueeze(1).float()
    return masked_loss(logits, union, valid)


def uv_instance_prototype_loss(embedding, instance_ids, valid, margin=1.0):
    """Use every valid pixel to compact each instance and separate instance centers.

    This is linear in the number of pixels and does not select anchors or
    randomly sample pixel pairs. Background is excluded from the color metric.
    """
    if embedding.ndim != 4 or instance_ids.ndim != 3 or valid.ndim != 4:
        raise ValueError('Expected embedding NCHW, instance ids NHW, and valid N1HW')
    terms = []
    for emb, ids, ok in zip(embedding.float(), instance_ids.long(), valid[:, 0].bool()):
        labels = [int(x) for x in torch.unique(ids[ok]).tolist() if x > 0]
        centers = []
        compact = []
        for label in labels:
            pixels = emb[:, ok & (ids == label)].transpose(0, 1)
            if pixels.numel() == 0:
                continue
            center = pixels.mean(0)
            centers.append(center)
            compact.append((pixels - center).pow(2).mean())
        if not centers:
            continue
        image_term = torch.stack(compact).mean()
        if len(centers) > 1:
            center_tensor = torch.stack(centers)
            distances = torch.pdist(center_tensor, p=2)
            image_term = image_term + F.relu(margin - distances).pow(2).mean()
        terms.append(image_term)
    return torch.stack(terms).mean() if terms else embedding.sum() * 0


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


def instance_group_loss(assignments, instance_ids, valid, max_points=96):
    """Make same-instance pixels share a slot and separate different regions."""
    if assignments.ndim != 4 or instance_ids.ndim != 3 or valid.ndim not in (3, 4):
        raise ValueError('Expected assignments N,K,H,W, instance ids N,H,W, valid N,H,W or N,1,H,W')
    if valid.ndim == 4:
        if valid.shape[1] != 1:
            raise ValueError('4D valid must have one channel')
        valid = valid[:, 0]
    terms = []
    for a, ids, ok in zip(assignments.float(), instance_ids.long(), valid.bool()):
        points = (ok & (ids > 0)).flatten().nonzero(as_tuple=False).flatten()
        if points.numel() < 2:
            continue
        points = points[:max_points]
        p = a.flatten(1)[:, points].transpose(0, 1)
        labels = ids.flatten()[points]
        affinity = (p @ p.transpose(0, 1)).clamp(1e-5, 1 - 1e-5)
        off_diag = ~torch.eye(points.numel(), device=points.device, dtype=torch.bool)
        same = labels[:, None].eq(labels[None, :]) & off_diag
        different = labels[:, None].ne(labels[None, :]) & off_diag
        image_terms = []
        if same.any():
            image_terms.append(F.binary_cross_entropy(affinity[same], torch.ones_like(affinity[same])))
        if different.any():
            image_terms.append(F.binary_cross_entropy(affinity[different], torch.zeros_like(affinity[different])))
        if image_terms:
            terms.append(torch.stack(image_terms).mean())
    return torch.stack(terms).mean() if terms else assignments.sum() * 0


def candidate_instance_loss(candidate_masks, instance_ids, valid):
    """Match candidate slots to every annotated color instance.

    The final prediction is still one candidate, but every instance receives
    a candidate-level target during training. Matching is detached so the
    assignment itself does not become a second unstable optimization path.
    """
    if candidate_masks.ndim != 4 or instance_ids.ndim != 3 or valid.ndim != 4:
        raise ValueError('Expected candidate masks N,K,H,W, instance ids N,H,W, valid N,1,H,W')
    terms = []
    for candidates, ids, ok in zip(candidate_masks.float(), instance_ids.long(), valid[:, 0].bool()):
        labels = [int(x) for x in torch.unique(ids[ok]).tolist() if x > 0]
        if not labels:
            continue
        targets = torch.stack([(ids == label) & ok for label in labels]).float()
        # Pairwise soft IoU is used only to choose a one-to-one target slot.
        overlap = torch.einsum('khw,mhw->km', candidates, targets)
        denom = candidates.sum((1, 2), keepdim=False)[:, None] + targets.sum((1, 2))[None, :] - overlap
        quality = overlap / denom.clamp_min(1e-6)
        order = quality.detach().flatten().argsort(descending=True)
        used_k, used_m = set(), set()
        matches = []
        for flat in order.tolist():
            k, m = divmod(flat, len(labels))
            if k not in used_k and m not in used_m:
                used_k.add(k); used_m.add(m); matches.append((k, m))
            if len(used_m) == len(labels) or len(used_k) == candidates.shape[0]:
                break
        assigned = torch.zeros_like(candidates)
        for k, m in matches:
            assigned[k] = targets[m]
        bce = F.binary_cross_entropy(candidates.clamp(1e-5, 1 - 1e-5), assigned)
        inter = (candidates * assigned).sum((1, 2))
        dice = 1 - (2 * inter + 1e-6) / (candidates.sum((1, 2)) + assigned.sum((1, 2)) + 1e-6)
        terms.append((bce + dice).mean())
    return torch.stack(terms).mean() if terms else candidate_masks.sum() * 0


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

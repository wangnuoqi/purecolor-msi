"""Native-size residual U-Nets; fusion has two encoders and one decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from .relations import ColorRelations, UVDifferenceFusion
from .features import LogChroma, RGBHistogram, valid_pixels

ARCHITECTURE_REVISION = 'v3_rgb_per_image_darkest2pct_brightness098'
EXPC_ARCHITECTURE_REVISION = 'v3_expc_unet_pure_candidates_hard_area_aggregation'


def architecture_revision(candidate_slots=0, color_relations=False, downsample_stages=3, group_regions=False, group_slots=8,
                          uv_difference_fusion=False):
    if type(downsample_stages) is not int or downsample_stages not in (2, 3):
        raise ValueError('downsample_stages must be 2 or 3')
    if group_regions:
        revision = 'v4_j_rgb_unique_mask_uv_instance_metric_fusion_v3'
    elif uv_difference_fusion:
        revision = 'v4_rgb_uv_difference_fusion_instance_supervision_v1'
    elif color_relations:
        revision = 'v4_rgb_uv_gated_candidates_selector_v3'
    else:
        revision = EXPC_ARCHITECTURE_REVISION if candidate_slots >= 2 else ARCHITECTURE_REVISION
    return revision if downsample_stages == 3 else revision + '_downsample2'


def aggregate_candidates(pure_probability, group_logits, valid, temperature=0.03, hard=False):
    """Softly group likely-pure pixels, sum group areas, and select the largest.

    During training, a straight-through hard selection gives a discrete largest
    group in the forward pass while retaining gradients through the soft area
    ranking. Evaluation uses a hard argmax selection.
    """
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    if pure_probability.ndim != 4 or group_logits.ndim != 4:
        raise ValueError('Expected NCHW pure scores and group logits')
    if group_logits.shape[0] != pure_probability.shape[0] or group_logits.shape[-2:] != pure_probability.shape[-2:]:
        raise ValueError('Pure scores and group logits must share batch and spatial dimensions')
    if valid.shape != pure_probability.shape:
        raise ValueError('valid must have the same shape as pure_probability')
    assignments = group_logits.float().softmax(dim=1)
    valid_float = valid.float()
    candidate_masks = pure_probability.float() * assignments * valid_float
    areas = candidate_masks.sum(dim=(2, 3))
    valid_count = valid_float.sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1).clamp_min(1.)
    relative_areas = areas / valid_count
    soft_weights = (relative_areas / temperature).softmax(dim=1)
    if hard:
        chosen = areas.argmax(dim=1)
        selection = torch.nn.functional.one_hot(chosen, num_classes=areas.shape[1]).to(areas.dtype)
    else:
        chosen = areas.argmax(dim=1)
        hard_weights = torch.nn.functional.one_hot(chosen, num_classes=areas.shape[1]).to(areas.dtype)
        selection = hard_weights - soft_weights.detach() + soft_weights
    selected_probability = (candidate_masks * selection[:, :, None, None]).sum(dim=1, keepdim=True)
    return selected_probability, candidate_masks, areas, selection, assignments


def groups(channels):
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                  nn.GroupNorm(groups(cout), cout), nn.ReLU(),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                  nn.GroupNorm(groups(cout), cout))
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, cin, widths, hist_channels=0):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualBlock(cin if i == 0 else widths[i-1], w)
                                     for i, w in enumerate(widths)])
        self.hist_fuse = nn.Conv2d(widths[2] + hist_channels, widths[2], 1) if hist_channels else None
    def forward(self, x, hist=None):
        out = []
        for i, block in enumerate(self.blocks):
            if i:
                x = F.avg_pool2d(x, 2)
            x = block(x)
            if i == 2 and self.hist_fuse is not None:
                h = F.interpolate(hist, size=x.shape[-2:], mode='bilinear', align_corners=False)
                x = x + self.hist_fuse(torch.cat((x, h), 1))
            out.append(x)
        return out


class MaskPredictor(nn.Module):
    def __init__(self, variant, width=24, hist_bins=32, hist_window=16, hist_stride=4,
                 input_color_space='srgb', candidate_slots=0, aggregation_temperature=0.03, color_relations=False, relation_anchors=64,
                 downsample_stages=3, candidate_mass_fraction_threshold=0.0,
                 group_regions=False, group_slots=8, uv_difference_fusion=False):
        super().__init__()
        if variant not in ('rgb', 'uv', 'rgb_uv'):
            raise ValueError(variant)
        self.variant = variant
        self.input_color_space = input_color_space
        self.candidate_slots = candidate_slots
        self.group_regions = group_regions
        self.uv_difference_fusion = uv_difference_fusion
        self.aggregation_temperature = aggregation_temperature
        if type(downsample_stages) is not int or downsample_stages not in (2, 3):
            raise ValueError('downsample_stages must be 2 or 3')
        widths = [width * 2**i for i in range(downsample_stages + 1)]
        self.uv_features = LogChroma(input_color_space) if (variant != 'rgb' or group_regions or uv_difference_fusion) else None
        self.rgb_encoder = Encoder(4, widths, 16) if variant != 'uv' else None
        self.rgb_hist = RGBHistogram(hist_bins, hist_window, hist_stride, input_color_space)
        self.rgb_hist_encoder = nn.Sequential(nn.Conv2d(3*hist_bins+1, 16, 1), nn.ReLU()) if variant != 'uv' else None
        self.uv_encoder = Encoder(3, widths, 16) if variant != 'rgb' else None
        # G's RGB variant uses raw UV only for the post-RGB gate. It does not
        # run the full UV encoder, so do not register an unused histogram path.
        self.hist_encoder = (nn.Sequential(nn.Conv2d(3*hist_bins+1, 16, 1), nn.ReLU())
                             if variant != 'rgb' else None)
        self.fuse = nn.ModuleList([nn.Conv2d(w*2, w, 1) for w in widths]) if variant == 'rgb_uv' else None
        self.decoder = nn.ModuleList([ResidualBlock(widths[i+1] + widths[i], widths[i])
                                      for i in reversed(range(downsample_stages))])
        self.relations = (ColorRelations(
            width, relation_anchors,
            mass_fraction_threshold=candidate_mass_fraction_threshold)
            if color_relations else None)
        self.uv_difference = UVDifferenceFusion() if uv_difference_fusion else None
        self.head = nn.Identity() if color_relations else nn.Conv2d(width, 1, 1)
        self.uv_pair_embedding = nn.Sequential(nn.Conv2d(2, width, 1), nn.ReLU()) if group_regions and variant != 'uv' else None
        self.uv_gate = (nn.Sequential(
            nn.Conv2d(width, width, 1), nn.ReLU(), nn.Conv2d(width, 1, 1))
            if group_regions else None)
        self.candidate_group_head = (nn.Conv2d(width, candidate_slots, 1)
                                     if candidate_slots >= 2 else None)

    def forward(self, rgb):
        valid = valid_pixels(rgb, self.input_color_space)
        rgb = rgb.masked_fill(~valid, 0.)
        rgb_hist = self.rgb_hist(rgb, valid)
        a = None
        if self.rgb_encoder:
            hist = self.rgb_hist_encoder(rgb_hist)
            centered = ((rgb-.5)*2).masked_fill(~valid, 0.)
            a = self.rgb_encoder(torch.cat((centered, valid.float()), 1), hist)
        b = None
        raw_uv = None
        if self.uv_encoder:
            uv, _ = self.uv_features(rgb)
            raw_uv = uv
            b = self.uv_encoder(torch.cat((uv, valid.float()), 1), self.hist_encoder(rgb_hist))
        feats = [layer(torch.cat((x, y), 1)) for layer, x, y in zip(self.fuse, a, b)] if self.fuse else (a if a is not None else b)
        x = feats[-1]
        for block, skip in zip(self.decoder, reversed(feats[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat((x, skip), 1))
        if self.group_regions:
            if raw_uv is None:
                safe = rgb.masked_fill(~valid, 0.)
                raw_uv, _ = self.uv_features(safe)
            uv_embed = self.uv_pair_embedding(raw_uv)
            pure_logits = self.head(x)
            rgb_probability = pure_logits.sigmoid()
            # Build the colour reference from the RGB prediction itself.  This
            # is available at inference time and avoids choosing an arbitrary
            # pixel or passing instance IDs into the model.  The embedding is
            # dense, so every pixel contributes in proportion to RGB purity.
            valid_float = valid.float()
            reference_weight = rgb_probability * valid_float
            uv_reference = (uv_embed * reference_weight).sum((2, 3), keepdim=True)
            uv_reference = uv_reference / reference_weight.sum((2, 3), keepdim=True).clamp_min(1e-6)
            uv_difference = (uv_embed - uv_reference).abs()
            uv_gate_logits = self.uv_gate(uv_difference)
            uv_gate_probability = uv_gate_logits.sigmoid()
            # A pixel is a candidate only when RGB purity and UV consistency
            # agree. UV can suppress RGB false positives, but cannot create
            # a candidate where the RGB branch sees no pure region.
            gated_probability = rgb_probability * uv_gate_probability
            selected_probability = gated_probability
            max_logits = torch.logit(selected_probability.clamp(1e-5, 1 - 1e-5))
            return {'pure_logits': pure_logits, 'max_logits': max_logits,
                    'pure_probability': pure_logits.sigmoid(), 'max_probability': selected_probability,
                    'rgb_probability': rgb_probability,
                    'uv_gate_logits': uv_gate_logits, 'uv_gate_probability': uv_gate_probability,
                    'gated_probability': gated_probability,
                    'fused_probability': selected_probability,
                    'uv_probability': uv_gate_probability,
                    'uv_embedding': uv_embed,
                    'uv_reference': uv_reference,
                    'uv_difference': uv_difference,
                    }
        if self.relations is not None:
            return self.relations(x, rgb, valid, self.input_color_space)
        pure_logits = self.head(x)
        if self.uv_difference is not None:
            uv, _ = self.uv_features(rgb)
            output = self.uv_difference(uv, pure_logits.sigmoid(), valid)
            output['rgb_logits'] = pure_logits
            return output
        if self.candidate_group_head is None:
            return pure_logits
        selected_probability, candidate_masks, areas, selection, assignments = aggregate_candidates(
            pure_logits.sigmoid(), self.candidate_group_head(x), valid,
            temperature=self.aggregation_temperature,
            hard=not self.training,
        )
        max_logits = torch.logit(selected_probability.clamp(1e-5, 1 - 1e-5))
        return {
            'pure_logits': pure_logits,
            'max_logits': max_logits,
            'pure_probability': pure_logits.sigmoid(),
            'max_probability': selected_probability,
            'candidate_masks': candidate_masks,
            'candidate_areas': areas,
            'selection_weights': selection,
            'candidate_assignments': assignments,
        }

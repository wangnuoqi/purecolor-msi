"""Single source of truth for all three v1 experiments."""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    split_csv: str
    validation_csv: str = ''
    additional_train_csv: str = ''
    image_column: str = 'image_gamma_bilateral'
    validation_image_column: str = ''
    additional_train_image_column: str = ''
    input_color_space: str = 'srgb'
    seed: int = 20261117
    epochs: int = 100
    batch_size: int = 8
    workers: int = 4
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    width: int = 24
    downsample_stages: int = 3
    hist_bins: int = 32
    hist_window: int = 16
    hist_stride: int = 4
    threshold: float = .5
    amp: bool = True
    grad_clip: float = 1.0
    pin_memory: bool = False
    color_relations: bool = False
    uv_difference_fusion: bool = False
    uv_rgb_aux_weight: float = 0.5
    relation_anchors: int = 64
    relation_loss_weight: float = 0.1
    uv_relation_loss_weight: float = 0.0
    selector_loss_weight: float = 0.0
    candidate_mass_fraction_threshold: float = 0.0
    candidate_slots: int = 0
    aggregation_temperature: float = 0.03
    pure_aux_weight: float = 0.5
    group_compact_weight: float = 0.05
    group_regions: bool = False
    group_slots: int = 8
    group_loss_weight: float = 1.0
    candidate_instance_loss_weight: float = 1.0
    uv_gate_loss_weight: float = 0.5
    uv_instance_loss_weight: float = 1.0

    def normalized(self):
        out = asdict(self)
        self.validate_uv_supervision()
        # Do not change A-E checkpoint configs or comparison fingerprints.
        if self.uv_relation_loss_weight == 0:
            out.pop('uv_relation_loss_weight')
        if self.selector_loss_weight == 0:
            out.pop('selector_loss_weight')
        if type(self.downsample_stages) is not int or self.downsample_stages not in (2, 3):
            raise ValueError('downsample_stages must be 2 or 3')
        # Preserve the exact config fingerprint of existing A-D runs.
        if self.downsample_stages == 3:
            out.pop('downsample_stages')
        if not self.color_relations:
            for field in ('color_relations', 'relation_anchors', 'relation_loss_weight'):
                out.pop(field)
        if not self.uv_difference_fusion:
            out.pop('uv_difference_fusion')
            out.pop('uv_rgb_aux_weight')
        if self.relation_anchors < 1 or self.relation_loss_weight < 0:
            raise ValueError('Invalid relation settings')
        if self.color_relations and self.candidate_slots:
            raise ValueError('Relations and candidate head cannot be combined')
        if self.group_regions and self.color_relations:
            raise ValueError('group_regions cannot be combined with fixed-anchor relations')
        if self.uv_difference_fusion and (self.color_relations or self.group_regions or self.candidate_slots):
            raise ValueError('uv_difference_fusion cannot be combined with other region heads')
        if self.group_regions and self.group_slots < 2:
            raise ValueError('group_slots must be at least 2')
        if self.group_loss_weight < 0:
            raise ValueError('group_loss_weight must be nonnegative')
        if self.candidate_instance_loss_weight < 0:
            raise ValueError('candidate_instance_loss_weight must be nonnegative')
        if self.uv_gate_loss_weight < 0:
            raise ValueError('uv_gate_loss_weight must be nonnegative')
        if self.uv_instance_loss_weight < 0:
            raise ValueError('uv_instance_loss_weight must be nonnegative')
        out['split_csv'] = str(Path(self.split_csv).resolve())
        if self.validation_csv:
            out['validation_csv'] = str(Path(self.validation_csv).resolve())
        if self.additional_train_csv:
            out['additional_train_csv'] = str(Path(self.additional_train_csv).resolve())
        else:
            out.pop('additional_train_csv')
            out.pop('additional_train_image_column')
        if not self.candidate_slots:
            for field in ('candidate_slots', 'aggregation_temperature',
                          'pure_aux_weight', 'group_compact_weight'):
                out.pop(field)
        elif self.candidate_slots < 2:
            raise ValueError('candidate_slots must be at least 2 for Exp-C')
        if self.aggregation_temperature <= 0 or self.pure_aux_weight < 0 or self.group_compact_weight < 0:
            raise ValueError('Invalid Exp-C aggregation or auxiliary loss settings')
        if self.selector_loss_weight < 0:
            raise ValueError('selector_loss_weight must be nonnegative')
        if (not math.isfinite(self.uv_rgb_aux_weight) or self.uv_rgb_aux_weight < 0):
            raise ValueError('uv_rgb_aux_weight must be finite and nonnegative')
        if (not math.isfinite(self.candidate_mass_fraction_threshold)
                or self.candidate_mass_fraction_threshold < 0
                or self.candidate_mass_fraction_threshold >= 1):
            raise ValueError('candidate_mass_fraction_threshold must be in [0, 1)')
        if self.candidate_mass_fraction_threshold == 0:
            out.pop('candidate_mass_fraction_threshold')
        if not self.group_regions:
            for field in ('group_regions', 'group_slots', 'group_loss_weight', 'uv_gate_loss_weight'):
                out.pop(field)
        return out

    def validate_uv_supervision(self):
        weight = self.uv_relation_loss_weight
        if (not isinstance(weight, (int, float)) or isinstance(weight, bool)
                or not math.isfinite(weight) or weight < 0
                or (weight > 0 and not (self.color_relations or self.uv_difference_fusion))):
            raise ValueError('uv_relation_loss_weight must be finite and nonnegative; positive weight requires a UV relation head')


def load_config(path=None, split_csv=None):
    values = {}
    base = Path.cwd()
    if path:
        p = Path(path).resolve()
        values = json.loads(p.read_text())
        base = p.parent
        if values.get('split_csv') and not Path(values['split_csv']).is_absolute():
            values['split_csv'] = str((base / values['split_csv']).resolve())
        if values.get('validation_csv') and not Path(values['validation_csv']).is_absolute():
            values['validation_csv'] = str((base / values['validation_csv']).resolve())
        if values.get('additional_train_csv') and not Path(values['additional_train_csv']).is_absolute():
            values['additional_train_csv'] = str((base / values['additional_train_csv']).resolve())
    if split_csv:
        values['split_csv'] = str(Path(split_csv).resolve())
    if not values.get('split_csv'):
        raise ValueError('split_csv is required')
    cfg = Config(**values)
    cfg.validate_uv_supervision()
    if type(cfg.downsample_stages) is not int or cfg.downsample_stages not in (2, 3):
        raise ValueError('downsample_stages must be 2 or 3')
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.width < 4 or cfg.workers < 0:
        raise ValueError('Invalid training configuration')
    if not 0 < cfg.threshold < 1 or cfg.learning_rate <= 0 or cfg.weight_decay < 0:
        raise ValueError('Invalid optimizer or threshold configuration')
    if not 0 <= cfg.min_learning_rate <= cfg.learning_rate or cfg.grad_clip <= 0:
        raise ValueError('Invalid learning rate schedule or gradient clipping')
    if cfg.hist_bins < 2 or cfg.hist_stride < 1 or cfg.hist_window < cfg.hist_stride:
        raise ValueError('Histogram window must be at least its positive stride')
    if cfg.input_color_space not in ('srgb', 'display_p3', 'linear_rgb'):
        raise ValueError('input_color_space must be srgb, display_p3, or linear_rgb')
    if cfg.image_column not in (
        'image_grayworld_gamma', 'image_norm_srgb', 'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
        'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
    ):
        raise ValueError('image_column must select one generated image variant')
    if cfg.validation_csv and not cfg.validation_image_column:
        cfg.validation_image_column = cfg.image_column
    if cfg.additional_train_csv and not cfg.additional_train_image_column:
        cfg.additional_train_image_column = cfg.image_column
    if cfg.validation_image_column and cfg.validation_image_column not in (
        'image_grayworld_gamma', 'image_norm_srgb', 'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
        'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
    ):
        raise ValueError('validation_image_column must select one generated image variant')
    if cfg.additional_train_image_column and cfg.additional_train_image_column not in (
        'image_grayworld_gamma', 'image_norm_srgb', 'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
        'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
    ):
        raise ValueError('additional_train_image_column must select one generated image variant')
    if (cfg.hist_window - cfg.hist_stride) % 2:
        raise ValueError('Histogram window minus stride must be even')
    return cfg

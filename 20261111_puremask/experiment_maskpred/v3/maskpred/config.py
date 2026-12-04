"""Single source of truth for all three v1 experiments."""
import json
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
    hist_bins: int = 32
    hist_window: int = 16
    hist_stride: int = 4
    threshold: float = .5
    amp: bool = True
    grad_clip: float = 1.0
    pin_memory: bool = False
    candidate_slots: int = 0
    aggregation_temperature: float = 0.03
    pure_aux_weight: float = 0.5
    group_compact_weight: float = 0.05

    def normalized(self):
        out = asdict(self)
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
        return out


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
        'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
        'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
    ):
        raise ValueError('image_column must select one generated image variant')
    if cfg.validation_csv and not cfg.validation_image_column:
        cfg.validation_image_column = cfg.image_column
    if cfg.additional_train_csv and not cfg.additional_train_image_column:
        cfg.additional_train_image_column = cfg.image_column
    if cfg.validation_image_column and cfg.validation_image_column not in (
        'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
        'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
    ):
        raise ValueError('validation_image_column must select one generated image variant')
    if cfg.additional_train_image_column and cfg.additional_train_image_column not in (
        'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
        'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
    ):
        raise ValueError('additional_train_image_column must select one generated image variant')
    if (cfg.hist_window - cfg.hist_stride) % 2:
        raise ValueError('Histogram window minus stride must be even')
    return cfg

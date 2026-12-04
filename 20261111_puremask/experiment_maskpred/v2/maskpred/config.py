"""Single source of truth for all three v1 experiments."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    split_csv: str
    image_column: str = 'image_gamma_bilateral'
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

    def normalized(self):
        out = asdict(self)
        out['split_csv'] = str(Path(self.split_csv).resolve())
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
    if (cfg.hist_window - cfg.hist_stride) % 2:
        raise ValueError('Histogram window minus stride must be even')
    return cfg

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visualize.configs import AnalysisConfig


@dataclass(frozen=True)
class NormalizedSample:
    sample_id: str
    pred_white_point: list[float]
    gt_white_point: list[float]
    angular_error_deg: float


@dataclass(frozen=True)
class NormalizedModelResult:
    model_name: str
    source_type: str
    source_path: str
    num_samples: int
    samples: list[NormalizedSample]


def angular_error_deg(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    pred = pred / max(float(np.linalg.norm(pred)), eps)
    gt = gt / max(float(np.linalg.norm(gt)), eps)
    return float(np.degrees(np.arccos(np.clip(np.dot(pred, gt), -1.0, 1.0))))


def load_gt_white_point(config: AnalysisConfig, sample_id: str) -> np.ndarray:
    gt_path = config.gt_dir / f"{sample_id}.npy"
    gt = np.asarray(np.load(gt_path), dtype=np.float32)
    return gt.reshape(-1)


def build_normalized_sample(
    config: AnalysisConfig,
    sample_id: str,
    pred_white_point: list[float] | tuple[float, ...] | np.ndarray,
    source_path: Path,
) -> NormalizedSample:
    pred = validate_white_point_vector(
        pred_white_point,
        sample_id=sample_id,
        field_name="pred_white_point",
        source_path=source_path,
    )
    gt = validate_white_point_vector(
        load_gt_white_point(config, sample_id),
        sample_id=sample_id,
        field_name="gt_white_point",
        source_path=config.gt_dir / f"{sample_id}.npy",
    )
    return NormalizedSample(
        sample_id=sample_id,
        pred_white_point=pred.astype(float).tolist(),
        gt_white_point=gt.astype(float).tolist(),
        angular_error_deg=angular_error_deg(pred, gt),
    )


def build_normalized_result(
    model_name: str,
    source_type: str,
    source_path: Path,
    samples: list[NormalizedSample],
) -> NormalizedModelResult:
    return NormalizedModelResult(
        model_name=model_name,
        source_type=source_type,
        source_path=str(source_path),
        num_samples=len(samples),
        samples=samples,
    )


def validate_white_point_vector(
    values: list[float] | tuple[float, ...] | np.ndarray,
    *,
    sample_id: str,
    field_name: str,
    source_path: Path,
) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(
            f"Invalid {field_name} for sample_id={sample_id} from {source_path}: "
            "expected exactly 3 finite numeric values"
        )
    if float(np.linalg.norm(vector)) <= 0.0:
        raise ValueError(
            f"Invalid {field_name} for sample_id={sample_id} from {source_path}: "
            "zero-norm vectors are not allowed"
        )
    return vector


def ensure_unique_sample_id(
    seen_sample_ids: set[str],
    *,
    sample_id: str,
    source_path: Path,
) -> None:
    if sample_id in seen_sample_ids:
        raise ValueError(
            f"Found duplicate sample_id={sample_id} in normalized source {source_path}"
        )
    seen_sample_ids.add(sample_id)

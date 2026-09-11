from __future__ import annotations

import json

from visualize.adapters.common import (
    NormalizedModelResult,
    build_normalized_result,
    build_normalized_sample,
    ensure_unique_sample_id,
)
from visualize.configs import AnalysisConfig, ModelSource


def normalize_epcc_result_json(
    config: AnalysisConfig,
    source: ModelSource,
) -> NormalizedModelResult:
    raw = json.loads(source.path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"EPCC source {source.path} must contain a top-level JSON object"
        )
    samples = []
    seen_sample_ids: set[str] = set()
    for sample_id, sample_data in raw.items():
        if not isinstance(sample_data, dict):
            continue
        if "pred_wp" not in sample_data:
            raise ValueError(
                f"EPCC sample_id={sample_id} from {source.path} is missing required field pred_wp"
            )
        ensure_unique_sample_id(
            seen_sample_ids,
            sample_id=sample_id,
            source_path=source.path,
        )
        samples.append(
            build_normalized_sample(
                config=config,
                sample_id=sample_id,
                pred_white_point=sample_data["pred_wp"],
                source_path=source.path,
            )
        )
    return build_normalized_result(source.name, source.source_type, source.path, samples)

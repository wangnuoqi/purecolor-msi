from __future__ import annotations

import json

from visualize.adapters.common import (
    NormalizedModelResult,
    build_normalized_result,
    build_normalized_sample,
    ensure_unique_sample_id,
)
from visualize.configs import AnalysisConfig, ModelSource


def normalize_pcanet_sample_predictions(
    config: AnalysisConfig,
    source: ModelSource,
) -> NormalizedModelResult:
    raw = json.loads(source.path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "samples" in raw:
        raw = raw["samples"]
    if not isinstance(raw, list):
        raise ValueError(
            f"PCANet source {source.path} must contain a top-level JSON list"
        )
    samples = []
    seen_sample_ids: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(
                f"PCANet source {source.path} must contain object items with required fields"
            )
        if "sample_id" not in item:
            raise ValueError(
                f"PCANet item in {source.path} is missing required field sample_id"
            )
        if "pred_white_point" not in item:
            raise ValueError(
                f"PCANet item for sample_id={item['sample_id']} in {source.path} is missing required field pred_white_point"
            )
        sample_id = item["sample_id"]
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(
                f"PCANet item in {source.path} must use a non-empty string sample_id"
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
                pred_white_point=item["pred_white_point"],
                source_path=source.path,
            )
        )
    return build_normalized_result(source.name, source.source_type, source.path, samples)

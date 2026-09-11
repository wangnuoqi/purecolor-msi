from __future__ import annotations

from typing import Any

from visualize.adapters.common import NormalizedModelResult


def build_error_table(
    model_results: list[NormalizedModelResult],
) -> dict[str, dict[str, Any]]:
    model_names = [model_result.model_name for model_result in model_results]
    sample_ids = sorted(
        {
            sample.sample_id
            for model_result in model_results
            for sample in model_result.samples
        }
    )
    rows = {
        sample_id: {
            "sample_id": sample_id,
            "gt_white_point": None,
            "available_model_count": 0,
            "best_vote_count": 0,
            "worst_vote_count": 0,
            "models": {
                model_name: {
                    "pred_white_point": None,
                    "angular_error_deg": None,
                }
                for model_name in model_names
            },
        }
        for sample_id in sample_ids
    }

    for model_result in model_results:
        for sample in model_result.samples:
            row = rows[sample.sample_id]
            row["models"][model_result.model_name] = {
                "pred_white_point": list(sample.pred_white_point),
                "angular_error_deg": float(sample.angular_error_deg),
            }
            if row["gt_white_point"] is None:
                row["gt_white_point"] = list(sample.gt_white_point)
            row["available_model_count"] += 1
    return rows

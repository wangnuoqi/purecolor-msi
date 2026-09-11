from __future__ import annotations

import math
from typing import Any


def select_count(num_samples: int, top_k: int | None, top_ratio: float) -> int:
    if num_samples <= 0:
        return 0
    if top_k is not None:
        return max(1, min(num_samples, top_k))
    return max(1, math.ceil(num_samples * top_ratio))


def compute_best_and_worst_subsets(
    table: dict[str, dict[str, Any]],
    *,
    top_k: int | None,
    top_ratio: float,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    best_map: dict[str, set[str]] = {}
    worst_map: dict[str, set[str]] = {}

    for model_name in _extract_model_names(table):
        scored_samples = [
            (sample_id, float(model_metrics["angular_error_deg"]))
            for sample_id, row in table.items()
            if (model_metrics := row.get("models", {}).get(model_name)) is not None
            and model_metrics.get("angular_error_deg") is not None
        ]
        scored_samples.sort(key=lambda item: (item[1], item[0]))
        count = select_count(len(scored_samples), top_k, top_ratio)
        best_map[model_name] = {sample_id for sample_id, _ in scored_samples[:count]}
        worst_map[model_name] = {sample_id for sample_id, _ in scored_samples[-count:]}

    return best_map, worst_map


def mark_best_and_worst(
    table: dict[str, dict[str, Any]],
    *,
    top_k: int | None,
    top_ratio: float,
) -> dict[str, dict[str, Any]]:
    ranked = {
        sample_id: dict(row)
        for sample_id, row in table.items()
    }
    best_map, worst_map = compute_best_and_worst_subsets(
        ranked,
        top_k=top_k,
        top_ratio=top_ratio,
    )
    for sample_id, row in ranked.items():
        available_model_count = _count_available_models(row)
        row["available_model_count"] = available_model_count
        row["best_vote_count"] = sum(
            1 for sample_ids in best_map.values() if sample_id in sample_ids
        )
        row["worst_vote_count"] = sum(
            1 for sample_ids in worst_map.values() if sample_id in sample_ids
        )
    return ranked


def _extract_model_names(table: dict[str, dict[str, Any]]) -> list[str]:
    model_names: set[str] = set()
    for row in table.values():
        model_names.update(row.get("models", {}).keys())
    return sorted(model_names)


def _count_available_models(row: dict[str, Any]) -> int:
    return sum(
        1
        for model_metrics in row.get("models", {}).values()
        if model_metrics.get("angular_error_deg") is not None
    )

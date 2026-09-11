from __future__ import annotations


def compute_pairwise_subsets(
    model_a: str,
    model_b: str,
    worst_map: dict[str, set[str]],
    best_map: dict[str, set[str]],
) -> dict[str, set[str]]:
    a_worst = worst_map.get(model_a, set())
    b_worst = worst_map.get(model_b, set())
    a_best = best_map.get(model_a, set())
    b_best = best_map.get(model_b, set())
    return {
        "worst_overlap": a_worst & b_worst,
        "a_only_worst": a_worst - b_worst,
        "b_only_worst": b_worst - a_worst,
        "best_overlap": a_best & b_best,
        "a_only_best": a_best - b_best,
        "b_only_best": b_best - a_best,
    }

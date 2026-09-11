from __future__ import annotations

from typing import Any


def summarize_vote_rankings(
    table: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    rows = [dict(row) for row in table.values()]
    hardest = sorted(
        rows,
        key=lambda row: (
            -int(row.get("worst_vote_count", 0)),
            -int(row.get("available_model_count", 0)),
            row["sample_id"],
        ),
    )
    easiest = sorted(
        rows,
        key=lambda row: (
            -int(row.get("best_vote_count", 0)),
            -int(row.get("available_model_count", 0)),
            row["sample_id"],
        ),
    )
    return {
        "hardest_samples": hardest,
        "easiest_samples": easiest,
    }

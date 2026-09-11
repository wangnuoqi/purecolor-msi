from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from visualize.adapters import normalize_model_source
from visualize.analysis import build_error_table, compute_best_and_worst_subsets, mark_best_and_worst
from visualize.configs import load_analysis_config
from visualize.render.batch import (
    read_sample_ids_from_txt,
    render_batch,
    render_samples_from_txt,
    render_samples_from_txt_path,
)


def run_analysis(
    config_path: str | Path,
    top_ratio: float,
    top_k: int | None,
    render: bool = False,
) -> None:
    config = load_analysis_config(config_path)
    if config.sample_txts:
        if not config.models:
            for txt_path in config.sample_txts:
                render_samples_from_txt_path(config, txt_path)
            return
    if config.sample_txt is not None and not config.models:
        render_samples_from_txt(config)
        return
    normalized_dir = config.output_root / "normalized"
    reports_dir = config.output_root / "reports"
    rankings_dir = reports_dir / "rankings"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir.mkdir(parents=True, exist_ok=True)

    model_results = []
    for source in config.models:
        normalized = normalize_model_source(config, source)
        model_results.append(normalized)
        normalized_path = normalized_dir / f"{normalized.model_name}.json"
        normalized_path.write_text(
            json.dumps(asdict(normalized), indent=2),
            encoding="utf-8",
        )

    table = build_error_table(model_results)
    if config.sample_txts:
        sample_groups: list[Path | None] = list(config.sample_txts)
    elif config.sample_txt is not None:
        sample_groups = [config.sample_txt]
    else:
        sample_groups = [None]
    for sample_txt in sample_groups:
        group_table = table
        group_name = None
        if sample_txt is not None:
            selected_sample_ids = set(read_sample_ids_from_txt(sample_txt))
            group_table = {sample_id: row for sample_id, row in table.items() if sample_id in selected_sample_ids}
            group_name = sample_txt.stem
        ranked_table = mark_best_and_worst(group_table, top_k=top_k, top_ratio=top_ratio)
        _, worst_map = compute_best_and_worst_subsets(
            ranked_table,
            top_k=top_k,
            top_ratio=top_ratio,
        )

        reports_suffix = f"_{group_name}" if group_name is not None else ""
        _write_per_sample_error_table_csv(
            reports_dir / f"per_sample_error_table{reports_suffix}.csv",
            ranked_table,
        )
        for model_result in model_results:
            _write_model_ranking_csv(
                rankings_dir / f"{model_result.model_name}_worst{reports_suffix}.csv",
                model_name=model_result.model_name,
                sample_ids=worst_map.get(model_result.model_name, set()),
                ranked_table=ranked_table,
            )

        if render:
            render_batch(
                config,
                ranked_table,
                top_k=top_k,
                top_ratio=top_ratio,
                output_group_name=group_name,
            )


def _write_per_sample_error_table_csv(
    output_path: Path,
    ranked_table: dict[str, dict[str, Any]],
) -> None:
    model_names = _extract_model_names(ranked_table)
    fieldnames = [
        "sample_id",
        "gt_white_point",
        "available_model_count",
        "best_vote_count",
        "worst_vote_count",
    ]
    for model_name in model_names:
        fieldnames.append(f"{model_name}_pred_white_point")
        fieldnames.append(f"{model_name}_angular_error_deg")

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample_id in sorted(ranked_table):
            row = ranked_table[sample_id]
            csv_row: dict[str, Any] = {
                "sample_id": row["sample_id"],
                "gt_white_point": json.dumps(row["gt_white_point"]),
                "available_model_count": row["available_model_count"],
                "best_vote_count": row["best_vote_count"],
                "worst_vote_count": row["worst_vote_count"],
            }
            for model_name in model_names:
                model_metrics = row["models"][model_name]
                csv_row[f"{model_name}_pred_white_point"] = _maybe_json(
                    model_metrics["pred_white_point"]
                )
                csv_row[f"{model_name}_angular_error_deg"] = model_metrics[
                    "angular_error_deg"
                ]
            writer.writerow(csv_row)


def _write_model_ranking_csv(
    output_path: Path,
    *,
    model_name: str,
    sample_ids: set[str],
    ranked_table: dict[str, dict[str, Any]],
) -> None:
    fieldnames = [
        "sample_id",
        "angular_error_deg",
        "pred_white_point",
        "gt_white_point",
        "available_model_count",
        "best_vote_count",
        "worst_vote_count",
    ]
    ranked_sample_ids = sorted(
        sample_ids,
        key=lambda sample_id: (
            -float(ranked_table[sample_id]["models"][model_name]["angular_error_deg"]),
            sample_id,
        ),
    )
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample_id in ranked_sample_ids:
            row = ranked_table[sample_id]
            model_metrics = row["models"][model_name]
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "angular_error_deg": model_metrics["angular_error_deg"],
                    "pred_white_point": _maybe_json(model_metrics["pred_white_point"]),
                    "gt_white_point": json.dumps(row["gt_white_point"]),
                    "available_model_count": row["available_model_count"],
                    "best_vote_count": row["best_vote_count"],
                    "worst_vote_count": row["worst_vote_count"],
                }
            )


def _extract_model_names(ranked_table: dict[str, dict[str, Any]]) -> list[str]:
    model_names: set[str] = set()
    for row in ranked_table.values():
        model_names.update(row["models"].keys())
    return sorted(model_names)


def _maybe_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run visualize analysis and optional rendering.")
    parser.add_argument("--config", dest="config_path", required=True, help="Path to the visualization YAML config")
    parser.add_argument("--top-ratio", type=float, default=0.25, help="Ratio used for best/worst subset selection")
    parser.add_argument("--top-k", type=int, default=None, help="Optional fixed top-k override for best/worst subsets")
    parser.add_argument("--render", action="store_true", help="Render visualization outputs in addition to reports")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_analysis(
        config_path=args.config_path,
        top_ratio=args.top_ratio,
        top_k=args.top_k,
        render=args.render,
    )


if __name__ == "__main__":
    main()

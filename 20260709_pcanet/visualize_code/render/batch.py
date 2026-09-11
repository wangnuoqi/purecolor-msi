from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from visualize.analysis.multimodel import summarize_vote_rankings
from visualize.analysis.pairwise import compute_pairwise_subsets
from visualize.analysis.rankings import compute_best_and_worst_subsets, select_count
from visualize.configs import AnalysisConfig

from .image_ops import apply_white_balance, read_png_rgb, read_rgb_image
from .panel import render_multimodel_comparison


def render_samples_from_txt(config: AnalysisConfig) -> Path:
    if config.sample_txt is None:
        raise ValueError("sample_txt must be configured for sample-list rendering")
    return render_samples_from_txt_path(config, config.sample_txt)


def render_samples_from_txt_path(config: AnalysisConfig, txt_path: Path) -> Path:
    sample_ids = read_sample_ids_from_txt(txt_path)
    output_root = config.output_root / "visualizations" / txt_path.stem
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_root / "summary.json",
        {
            "sample_txt": str(txt_path),
            "sample_ids": sample_ids,
            "count": len(sample_ids),
        },
    )
    for index, sample_id in enumerate(sample_ids):
        rendered = _render_sample_triplet(config, sample_id)
        out_path = output_root / f"{index:03d}_{_safe_name(sample_id)}.png"
        Image.fromarray(rendered, mode="RGB").save(out_path)
    return output_root


def render_batch(
    config: AnalysisConfig,
    ranked_table: dict[str, dict[str, Any]],
    *,
    top_k: int | None,
    top_ratio: float,
    output_group_name: str | None = None,
) -> None:
    visual_root = config.output_root / "visualizations"
    if output_group_name is not None:
        visual_root = visual_root / output_group_name
    pairwise_root = visual_root / "pairwise"
    multimodel_root = visual_root / "multimodel"
    pairwise_root.mkdir(parents=True, exist_ok=True)
    multimodel_root.mkdir(parents=True, exist_ok=True)

    best_map, worst_map = compute_best_and_worst_subsets(
        ranked_table,
        top_k=top_k,
        top_ratio=top_ratio,
    )
    model_names = _extract_model_names(ranked_table)

    for model_a, model_b in combinations(model_names, 2):
        subsets = compute_pairwise_subsets(model_a, model_b, worst_map, best_map)
        pair_dir = pairwise_root / f"{_safe_name(model_a)}_vs_{_safe_name(model_b)}"
        pair_dir.mkdir(parents=True, exist_ok=True)
        _write_json(
            pair_dir / "summary.json",
            {
                "model_a": model_a,
                "model_b": model_b,
                "subsets": {name: sorted(sample_ids) for name, sample_ids in subsets.items()},
            },
        )
        _write_csv(
            pair_dir / "subset_samples.csv",
            _pairwise_rows(
                ranked_table=ranked_table,
                model_a=model_a,
                model_b=model_b,
                subsets=subsets,
            ),
            [
                "subset",
                "sample_id",
                "model_a_angular_error_deg",
                "model_b_angular_error_deg",
                "gt_white_point",
            ],
        )
        for subset_name, sample_ids in subsets.items():
            subset_dir = pair_dir / subset_name
            subset_dir.mkdir(parents=True, exist_ok=True)
            for index, sample_id in enumerate(
                _sort_pairwise_samples(
                    ranked_table=ranked_table,
                    sample_ids=sample_ids,
                    model_a=model_a,
                    model_b=model_b,
                    subset_name=subset_name,
                )
            ):
                rendered = _render_pair_comparison(
                    config=config,
                    ranked_table=ranked_table,
                    sample_id=sample_id,
                    model_a=model_a,
                    model_b=model_b,
                )
                out_path = subset_dir / f"{index:03d}_{_safe_name(sample_id)}.png"
                Image.fromarray(rendered, mode="RGB").save(out_path)

    hardest_samples = summarize_vote_rankings(ranked_table)["hardest_samples"]
    if output_group_name is not None:
        selected = hardest_samples
        multimodel_dir = multimodel_root / "all_samples"
        summary_payload = {
            "count": len(selected),
            "sample_ids": [row["sample_id"] for row in selected],
        }
    else:
        top_n = select_count(len(hardest_samples), top_k, top_ratio)
        selected = hardest_samples[:top_n]
        multimodel_dir = multimodel_root / "hardest_by_worst_vote_topN"
        summary_payload = {
            "top_n": top_n,
            "sample_ids": [row["sample_id"] for row in selected],
        }

    multimodel_dir.mkdir(parents=True, exist_ok=True)
    _write_json(multimodel_dir / "summary.json", summary_payload)
    _write_csv(
        multimodel_dir / "samples.csv",
        _multimodel_rows(selected),
        [
            "sample_id",
            "available_model_count",
            "best_vote_count",
            "worst_vote_count",
        ],
    )
    for index, row in enumerate(selected):
        sample_id = row["sample_id"]
        rendered = _render_multimodel_comparison_for_row(config, row)
        out_path = multimodel_dir / f"{index:03d}_{_safe_name(sample_id)}.png"
        Image.fromarray(rendered, mode="RGB").save(out_path)


def _render_pair_comparison(
    *,
    config: AnalysisConfig,
    ranked_table: dict[str, dict[str, Any]],
    sample_id: str,
    model_a: str,
    model_b: str,
) -> np.ndarray:
    row = ranked_table[sample_id]
    jpg, raw_png = _load_sample_images(config, sample_id)
    gt_wb = apply_white_balance(raw_png, np.asarray(row["gt_white_point"], dtype=np.float32))
    model_panels = [
        (
            model_a,
            apply_white_balance(raw_png, np.asarray(row["models"][model_a]["pred_white_point"], dtype=np.float32)),
            float(row["models"][model_a]["angular_error_deg"]),
        ),
        (
            model_b,
            apply_white_balance(raw_png, np.asarray(row["models"][model_b]["pred_white_point"], dtype=np.float32)),
            float(row["models"][model_b]["angular_error_deg"]),
        ),
    ]
    return render_multimodel_comparison(jpg, raw_png, gt_wb, model_panels)


def _render_multimodel_comparison_for_row(
    config: AnalysisConfig,
    row: dict[str, Any],
) -> np.ndarray:
    sample_id = row["sample_id"]
    jpg, raw_png = _load_sample_images(config, sample_id)
    gt_wb = apply_white_balance(raw_png, np.asarray(row["gt_white_point"], dtype=np.float32))
    model_panels = [
        (
            model_name,
            apply_white_balance(raw_png, np.asarray(model_metrics["pred_white_point"], dtype=np.float32)),
            float(model_metrics["angular_error_deg"]),
        )
        for model_name, model_metrics in sorted(row["models"].items())
        if model_metrics.get("angular_error_deg") is not None
        and model_metrics.get("pred_white_point") is not None
    ]
    return render_multimodel_comparison(jpg, raw_png, gt_wb, model_panels)


def _pairwise_rows(
    *,
    ranked_table: dict[str, dict[str, Any]],
    model_a: str,
    model_b: str,
    subsets: dict[str, set[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for subset_name, sample_ids in subsets.items():
        for sample_id in _sort_pairwise_samples(
            ranked_table=ranked_table,
            sample_ids=sample_ids,
            model_a=model_a,
            model_b=model_b,
            subset_name=subset_name,
        ):
            row = ranked_table[sample_id]
            rows.append(
                {
                    "subset": subset_name,
                    "sample_id": sample_id,
                    "model_a_angular_error_deg": row["models"][model_a]["angular_error_deg"],
                    "model_b_angular_error_deg": row["models"][model_b]["angular_error_deg"],
                    "gt_white_point": json.dumps(row["gt_white_point"]),
                }
            )
    return rows


def _multimodel_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "available_model_count": row["available_model_count"],
            "best_vote_count": row["best_vote_count"],
            "worst_vote_count": row["worst_vote_count"],
        }
        for row in rows
    ]


def _sort_pairwise_samples(
    *,
    ranked_table: dict[str, dict[str, Any]],
    sample_ids: set[str],
    model_a: str,
    model_b: str,
    subset_name: str,
) -> list[str]:
    reverse = "worst" in subset_name

    def key(sample_id: str) -> tuple[float, float, float, str]:
        row = ranked_table[sample_id]
        a_error = float(row["models"][model_a]["angular_error_deg"])
        b_error = float(row["models"][model_b]["angular_error_deg"])
        primary = max(a_error, b_error)
        secondary = min(a_error, b_error)
        if reverse:
            return (-primary, -secondary, -a_error, sample_id)
        return (primary, secondary, a_error, sample_id)

    return sorted(sample_ids, key=key)


def _load_sample_images(config: AnalysisConfig, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    jpg_path = _resolve_source_image(config.jpg_dir, sample_id, [".jpg", ".jpeg", ".png"])
    png_path = _resolve_source_image(config.png_dir, sample_id, [".png", ".jpg", ".jpeg"])
    return read_rgb_image(str(jpg_path)), read_png_rgb(str(png_path))


def _resolve_source_image(directory: Path, sample_id: str, extensions: list[str]) -> Path:
    candidates = _sample_id_candidates(sample_id)
    for candidate in candidates:
        path = directory / candidate
        if path.is_file():
            return path
        if path.suffix:
            continue
        for extension in extensions:
            variant = directory / f"{candidate}{extension}"
            if variant.is_file():
                return variant
    raise FileNotFoundError(
        f"Could not resolve source image for sample_id={sample_id} in {directory}"
    )


def _sample_id_candidates(sample_id: str) -> list[str]:
    raw_candidates = [
        sample_id,
        Path(sample_id).name,
        Path(sample_id).stem,
        _sample_prefix(sample_id),
    ]
    candidates: list[str] = []
    seen: set[str] = set()
    for candidate in raw_candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return candidates


def _sample_prefix(sample_id: str) -> str:
    token = "_1024x768_frameId_"
    if token in sample_id:
        return sample_id.split(token, 1)[0]
    return Path(sample_id).stem


def _render_sample_triplet(
    config: AnalysisConfig,
    sample_id: str,
) -> np.ndarray:
    jpg, raw_png = _load_sample_images(config, sample_id)
    gt_path = _resolve_source_image(config.gt_dir, sample_id, [".npy"])
    gt_wp = np.asarray(np.load(gt_path), dtype=np.float32).reshape(-1)
    gt_wb = apply_white_balance(raw_png, gt_wp)
    return render_multimodel_comparison(jpg, raw_png, gt_wb, [])


def read_sample_ids_from_txt(txt_path: Path) -> list[str]:
    sample_ids: list[str] = []
    with txt_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split()[0]
            if not sample_ids and token.lower() in {"sample_id", "sample_name", "name"}:
                continue
            sample_ids.append(token)
    if not sample_ids:
        raise ValueError(f"No sample ids found in txt file: {txt_path}")
    return sample_ids


def _extract_model_names(ranked_table: dict[str, dict[str, Any]]) -> list[str]:
    model_names: set[str] = set()
    for row in ranked_table.values():
        model_names.update(row.get("models", {}).keys())
    return sorted(model_names)


def _safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

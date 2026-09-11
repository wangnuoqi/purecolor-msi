#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from combo_pipeline_core import (
    ComboSpec,
    Stage1Config,
    Stage1Result,
    Stage2Config,
    Stage2Result,
    dbscan_labels,
    extract_patch_features,
    largest_cluster_indices,
    normalize_cube,
    pixel_coverage_mask,
    safe_div,
    selected_patch_ids_for_threshold,
)


@dataclass
class ComboPipelineResult:
    combo_spec: ComboSpec
    stage1: Stage1Result
    stage2: Stage2Result


def extract_combo_specs_for_group_size(
    payload: Dict[str, object],
    percentile: float,
    group_size: int,
) -> List[ComboSpec]:
    for percentile_row in payload["percentile_rows"]:
        if not np.isclose(float(percentile_row["percentile"]), float(percentile)):
            continue
        for size_row in percentile_row["size_rows"]:
            if int(size_row["group_size"]) != int(group_size):
                continue
            selected = size_row["selected_structure"]
            return [
                ComboSpec(
                    combo=tuple(int(ch) for ch in combo_channels),
                    stage1_threshold=float(threshold),
                    combo_token=str(token),
                )
                for token, combo_channels, threshold in zip(
                    selected["combo_tokens"],
                    selected["combo_channels"],
                    selected["threshold_values"],
                )
            ]
    raise ValueError(f"Requested percentile={percentile} group_size={group_size} not found in selection payload.")


def load_combo_specs_from_selection_json(
    selection_json: Path,
    percentile: float,
    group_size: int,
) -> List[ComboSpec]:
    payload = json.loads(selection_json.read_text(encoding="utf-8"))
    return extract_combo_specs_for_group_size(payload=payload, percentile=percentile, group_size=group_size)


def run_stage1_for_combo(
    cube: np.ndarray,
    combo_spec: ComboSpec,
    stage1_config: Stage1Config,
    coord_mode: str = "sum_ratio",
) -> Stage1Result:
    cube_norm = normalize_cube(cube)
    cube_3ch = cube_norm[..., [ch - 1 for ch in combo_spec.combo]]
    patch_features = extract_patch_features(
        cube_3ch=cube_3ch,
        win_h=stage1_config.win_h,
        win_w=stage1_config.win_w,
        stride_h=stage1_config.stride_h,
        stride_w=stage1_config.stride_w,
        coord_mode=coord_mode,
    )
    metrics = np.asarray([feat.metric for feat in patch_features], dtype=np.float64)
    selected_patch_ids = selected_patch_ids_for_threshold(metrics, combo_spec.stage1_threshold)
    return Stage1Result(
        combo_token=combo_spec.combo_token,
        combo=combo_spec.combo,
        metric_threshold=float(combo_spec.stage1_threshold),
        patch_bboxes=[feat.bbox for feat in patch_features],
        patch_features=patch_features,
        metrics=metrics,
        selected_patch_ids=selected_patch_ids.astype(int).tolist(),
    )


def voted_patch_ids_from_stage1_results(
    stage1_results: Sequence[Stage1Result],
    min_combo_fraction: float = 1.0,
) -> List[int]:
    if not (0.0 < min_combo_fraction <= 1.0):
        raise ValueError("min_combo_fraction must be in (0, 1].")
    if not stage1_results:
        return []

    min_votes = int(math.ceil(len(stage1_results) * min_combo_fraction))
    vote_count: Dict[int, int] = {}
    for stage1_result in stage1_results:
        for patch_id in stage1_result.selected_patch_ids:
            patch_id_int = int(patch_id)
            vote_count[patch_id_int] = vote_count.get(patch_id_int, 0) + 1
    return sorted(patch_id for patch_id, count in vote_count.items() if count >= min_votes)


def with_selected_patch_ids(stage1_result: Stage1Result, selected_patch_ids: Sequence[int]) -> Stage1Result:
    return Stage1Result(
        combo_token=stage1_result.combo_token,
        combo=stage1_result.combo,
        metric_threshold=stage1_result.metric_threshold,
        patch_bboxes=stage1_result.patch_bboxes,
        patch_features=stage1_result.patch_features,
        metrics=stage1_result.metrics,
        selected_patch_ids=[int(patch_id) for patch_id in selected_patch_ids],
    )


def shared_stage1_results_from_stage1_results(
    stage1_results: Sequence[Stage1Result],
    min_combo_fraction: float = 1.0,
) -> List[Stage1Result]:
    voted_patch_ids = voted_patch_ids_from_stage1_results(
        stage1_results=stage1_results,
        min_combo_fraction=min_combo_fraction,
    )
    return [with_selected_patch_ids(stage1_result, voted_patch_ids) for stage1_result in stage1_results]


def run_stage1_for_combos(
    cube: np.ndarray,
    combo_specs: Sequence[ComboSpec],
    stage1_config: Stage1Config,
    coord_mode: str = "sum_ratio",
) -> List[Stage1Result]:
    return [
        run_stage1_for_combo(
            cube=cube,
            combo_spec=combo_spec,
            stage1_config=stage1_config,
            coord_mode=coord_mode,
        )
        for combo_spec in combo_specs
    ]


def run_stage2_for_combo(
    image_shape: Sequence[int],
    stage1_result: Stage1Result,
    stage2_config: Stage2Config,
) -> Stage2Result:
    points = np.asarray([feat.coord for feat in stage1_result.patch_features], dtype=np.float64)
    threshold_idx = np.asarray(stage1_result.selected_patch_ids, dtype=int)
    threshold_points = points[threshold_idx] if threshold_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
    cluster_labels = dbscan_labels(
        threshold_points,
        eps=stage2_config.dbscan_eps,
        min_samples=stage2_config.dbscan_min_samples,
    )
    largest_cluster_local_idx = largest_cluster_indices(cluster_labels)
    clustered_patch_idx = (
        threshold_idx[largest_cluster_local_idx] if largest_cluster_local_idx.size > 0 else np.empty((0,), dtype=int)
    )
    pure_pixel_mask = pixel_coverage_mask(
        image_shape=image_shape,
        patch_bboxes=stage1_result.patch_bboxes,
        selected_patch_indices=clustered_patch_idx.tolist(),
    )
    total_patch_count = len(stage1_result.patch_features)
    pure_area_ratio = safe_div(float(np.sum(pure_pixel_mask)), float(int(image_shape[0]) * int(image_shape[1])))
    return Stage2Result(
        combo_token=stage1_result.combo_token,
        threshold_patch_ids=threshold_idx.astype(int).tolist(),
        clustered_patch_ids=clustered_patch_idx.astype(int).tolist(),
        pure_pixel_mask=pure_pixel_mask,
        pure_patch_ratio=safe_div(float(threshold_idx.size), float(total_patch_count)),
        clustered_patch_ratio=safe_div(float(clustered_patch_idx.size), float(total_patch_count)),
        pure_area_ratio=pure_area_ratio,
        pred_label="pure" if pure_area_ratio > stage2_config.image_pure_area_threshold else "mix",
        cluster_labels=cluster_labels,
    )


def run_combo_pipeline(
    cube: np.ndarray,
    combo_spec: ComboSpec,
    stage1_config: Stage1Config,
    stage2_config: Stage2Config,
) -> ComboPipelineResult:
    stage1_result = run_stage1_for_combo(
        cube=cube,
        combo_spec=combo_spec,
        stage1_config=stage1_config,
        coord_mode=stage2_config.coord_mode,
    )
    stage2_result = run_stage2_for_combo(
        image_shape=cube.shape[:2],
        stage1_result=stage1_result,
        stage2_config=stage2_config,
    )
    return ComboPipelineResult(combo_spec=combo_spec, stage1=stage1_result, stage2=stage2_result)


def run_shared_stage1_vote_pipeline(
    cube: np.ndarray,
    combo_specs: Sequence[ComboSpec],
    stage1_config: Stage1Config,
    stage2_config: Stage2Config,
    min_combo_fraction: float = 1.0,
) -> List[ComboPipelineResult]:
    stage1_results = run_stage1_for_combos(
        cube=cube,
        combo_specs=combo_specs,
        stage1_config=stage1_config,
        coord_mode=stage2_config.coord_mode,
    )
    shared_stage1_results = shared_stage1_results_from_stage1_results(
        stage1_results=stage1_results,
        min_combo_fraction=min_combo_fraction,
    )
    return [
        ComboPipelineResult(
            combo_spec=combo_spec,
            stage1=shared_stage1_result,
            stage2=run_stage2_for_combo(
                image_shape=cube.shape[:2],
                stage1_result=shared_stage1_result,
                stage2_config=stage2_config,
            ),
        )
        for combo_spec, shared_stage1_result in zip(combo_specs, shared_stage1_results)
    ]


def summarize_combo_result(result: ComboPipelineResult) -> Dict[str, object]:
    return {
        "combo_token": result.combo_spec.combo_token,
        "combo_channels": list(result.combo_spec.combo),
        "stage1_threshold": float(result.combo_spec.stage1_threshold),
        "stage1_selected_patch_ids": list(result.stage1.selected_patch_ids),
        "stage1_selected_patch_count": int(len(result.stage1.selected_patch_ids)),
        "stage2_clustered_patch_ids": list(result.stage2.clustered_patch_ids),
        "stage2_clustered_patch_count": int(len(result.stage2.clustered_patch_ids)),
        "pure_patch_ratio": float(result.stage2.pure_patch_ratio),
        "clustered_patch_ratio": float(result.stage2.clustered_patch_ratio),
        "pure_area_ratio": float(result.stage2.pure_area_ratio),
        "pred_label_stage2": str(result.stage2.pred_label),
    }

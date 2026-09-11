#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


DEFAULT_INPUT = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/near_equal_combo_structure_results/near_equal_combo_structures.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mean_mix_percentile_selection_results"
)


def structure_mean_mix_percentile(structure: Dict[str, object]) -> float:
    values = [float(item["mix_percentile_of_threshold"]) for item in structure["per_combo"]]
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _enrich_structure(structure: Dict[str, object]) -> Dict[str, object]:
    mix_values = [float(item["mix_percentile_of_threshold"]) for item in structure["per_combo"]]
    out = dict(structure)
    out["mean_mix_percentile"] = structure_mean_mix_percentile(structure)
    out["mix_percentile_values"] = mix_values
    return out


def select_min_mean_mix_percentile_structures(payload: Dict[str, object]) -> List[Dict[str, object]]:
    percentile_rows: List[Dict[str, object]] = []
    for row in payload["percentile_rows"]:
        by_size: Dict[int, List[Dict[str, object]]] = {}
        for structure in row["structures"]:
            size = int(structure["group_size"])
            by_size.setdefault(size, []).append(_enrich_structure(structure))

        size_rows = []
        for size in sorted(by_size.keys()):
            candidates = by_size[size]
            candidates.sort(
                key=lambda item: (
                    float(item["mean_mix_percentile"]),
                    float(item.get("threshold_span", 0.0)),
                    str(item["combo_tokens"][0]),
                )
            )
            size_rows.append(
                {
                    "group_size": size,
                    "candidate_count": len(candidates),
                    "selected_structure": candidates[0],
                }
            )
        percentile_rows.append({"percentile": float(row["percentile"]), "size_rows": size_rows})
    return percentile_rows


def run_analysis(input_path: Path, output_dir: Path) -> Path:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    percentile_rows = select_min_mean_mix_percentile_structures(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "min_mean_mix_percentile_selection.json"
    out_payload = {"input_path": str(input_path), "percentile_rows": percentile_rows}
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select the minimum mean-mix-percentile combo structure for each percentile and group size."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_analysis(args.input, args.output_dir)
    print(f"Saved results to: {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path

from step1_step2_holdout_eval import run_holdout_eval


THIS_DIR = Path(__file__).resolve().parent


def main() -> None:
    out_path = run_holdout_eval(
        pure_dir=THIS_DIR / "data" / "purecolor_new_blf",
        mix_dir=THIS_DIR / "data" / "mixcolor_new_blf",
        selected_images_path=THIS_DIR / "l2norm_result" / "step1 result l2norm" / "selected_images.json",
        threshold_json=THIS_DIR / "step1 result" / "threshold_search.json",
        step2_json=THIS_DIR / "step2 result" / "step2_rgbcoord_search.json",
        output_dir=THIS_DIR / "holdout result raw_on_l2split_58mix",
        image_pure_area_threshold=0.60,
        win_h=64,
        win_w=64,
        stride_h=32,
        stride_w=32,
    )
    print(f"Saved raw holdout eval on L2 split to: {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/d/nuoqi/Pure-Color/RGB-Feature"
DATA_ROOT="$ROOT/data/split_v2_norm"
GRID_SCRIPT="$ROOT/feat_extract_v6_casevis.py"
SW_SCRIPT="$ROOT/feat_extract_v6_sw_casevis.py"

run_grid() {
  local patch_size="$1"
  local dbscan_eps="$2"
  local chain_eps="$3"
  local input_path="$4"
  local output_dir="$5"

  python3 "$GRID_SCRIPT" \
    --input "$input_path" \
    --output_dir "$output_dir" \
    --patch_size "$patch_size" \
    --dbscan_eps "$dbscan_eps" \
    --chain_eps "$chain_eps" \
    --random_sample 0
}

run_sliding() {
  local win_size="$1"
  local dbscan_eps="$2"
  local chain_eps="$3"
  local input_path="$4"
  local output_dir="$5"

  python3 "$SW_SCRIPT" \
    --input "$input_path" \
    --output_dir "$output_dir" \
    --win_h "$win_size" \
    --win_w "$win_size" \
    --stride_h "$(( win_size / 2 ))" \
    --stride_w "$(( win_size / 2 ))" \
    --dbscan_eps "$dbscan_eps" \
    --chain_eps "$chain_eps" \
    --random_sample 0
}

run_grid 8 0.008 0.007 \
  "$DATA_ROOT/test_input" \
  "$ROOT/purecolor-vis/v6/grid/w_8/testinput"

run_grid 8 0.008 0.007 \
  "$DATA_ROOT/test_input_blf" \
  "$ROOT/purecolor-vis/v6/grid/w_8/testinput-blf"

run_grid 16 0.01 0.008 \
  "$DATA_ROOT/test_input" \
  "$ROOT/purecolor-vis/v6/grid/w_16/testinput"

run_grid 16 0.01 0.008 \
  "$DATA_ROOT/test_input_blf" \
  "$ROOT/purecolor-vis/v6/grid/w_16/testinput-blf"

run_sliding 8 0.005 0.0045 \
  "$DATA_ROOT/test_input" \
  "$ROOT/purecolor-vis/v6/slide-window/w_8/test_input"

run_sliding 8 0.005 0.0045 \
  "$DATA_ROOT/test_input_blf" \
  "$ROOT/purecolor-vis/v6/slide-window/w_8/testinput-blf"

run_sliding 16 0.008 0.0075 \
  "$DATA_ROOT/test_input" \
  "$ROOT/purecolor-vis/v6/slide-window/w_16/test_input"

run_sliding 16 0.008 0.0075 \
  "$DATA_ROOT/test_input_blf" \
  "$ROOT/purecolor-vis/v6/slide-window/w_16/testinput-blf"

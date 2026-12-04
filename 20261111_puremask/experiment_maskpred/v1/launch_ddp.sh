#!/usr/bin/env bash
# Physical GPU assignment is fixed for this experiment. Run from any directory.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mode="${1:-}"
if [[ -z "$mode" ]]; then
  echo 'Usage: bash launch_ddp.sh {rgb|uv|rgb_uv|uv_then_rgb_uv} [train.py options]'
  exit 2
fi
shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_MODULE_LOADING=LAZY
training_python="${TRAIN_PYTHON:-python}"

launch_one() {
  local model="$1" gpu_ids="$2"
  shift 2
  export CUDA_VISIBLE_DEVICES="$gpu_ids"
  echo "Launching model=$model CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES world=2 backend=nccl"
  # --standalone allocates a rendezvous port automatically, so concurrent GPU pairs do not share a fixed port.
  "$training_python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
    train.py --config config.json --output-dir runs/v2_dngpreview_display_p3 "$@" --model "$model"
}

case "$mode" in
  rgb) launch_one rgb 0,1 "$@" ;;
  uv) launch_one uv 2,3 "$@" ;;
  rgb_uv) launch_one rgb_uv 2,3 "$@" ;;
  uv_then_rgb_uv)
    launch_one uv 2,3 "$@" && launch_one rgb_uv 2,3 "$@"
    ;;
  *) echo "Unknown mode: $mode"; exit 2 ;;
esac

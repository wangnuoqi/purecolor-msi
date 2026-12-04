#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "${1:-}" in
  exp-a|exp-b) gpu_ids=0,1 ;;
  exp-c) gpu_ids=2,3 ;;
  *) echo 'Usage: bash launch_ddp.sh exp-a|exp-b|exp-c [--resume] [--stop-after-epoch N]' >&2; exit 2 ;;
esac
experiment="$1"
shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_ids"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_MODULE_LOADING=LAZY
echo "Launching $experiment CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES world=2 backend=nccl"
"${TRAIN_PYTHON:-python}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  train.py --experiment "$experiment" "$@"

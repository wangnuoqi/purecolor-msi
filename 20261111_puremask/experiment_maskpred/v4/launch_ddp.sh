#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "${1:-}" in
  exp-a) gpu_ids=0,1 ;;
  exp-b) gpu_ids=2,3 ;;
  exp-c) gpu_ids=0,1 ;;
  exp-d) gpu_ids=2,3 ;;
  exp-e) gpu_ids=0,1 ;;
  exp-f) gpu_ids=2,3 ;;
  exp-g) gpu_ids=0,1 ;;
  exp-h) gpu_ids=2,3 ;;
  exp-i) gpu_ids=0,1 ;;
  exp-j) gpu_ids=2,3 ;;
  exp-k) gpu_ids=2,3 ;;
  *) echo 'Usage: bash launch_ddp.sh exp-a|exp-b|exp-c|exp-d|exp-e|exp-f|exp-g|exp-h|exp-i|exp-j|exp-k [--resume|--overwrite] [--stop-after-epoch N]' >&2; exit 2 ;;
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
if [[ "$experiment" == exp-c || "$experiment" == exp-d || "$experiment" == exp-e || "$experiment" == exp-f || "$experiment" == exp-g || "$experiment" == exp-h || "$experiment" == exp-i || "$experiment" == exp-j || "$experiment" == exp-k ]]; then
  input_variant=norm_srgb
else
  input_variant=grayworld_gamma
fi
manifest_extra=()
if [[ "$experiment" == exp-i || "$experiment" == exp-k ]]; then
  manifest_extra+=(--addv3)
fi
"${TRAIN_PYTHON:-python}" prepare_manifests.py --variant "$input_variant" --defer-file-checks "${manifest_extra[@]}"
echo "Launching $experiment CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES world=2 backend=nccl"
"${TRAIN_PYTHON:-python}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  train.py --experiment "$experiment" "$@"

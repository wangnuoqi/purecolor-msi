#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-2,3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_MODULE_LOADING=LAZY
echo "Launching V5 Exp-A CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES world=2 backend=nccl global_batch=8"
"${TRAIN_PYTHON:-python}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  train_exp_a.py --config config_exp_a_candidate_groups.json "$@"

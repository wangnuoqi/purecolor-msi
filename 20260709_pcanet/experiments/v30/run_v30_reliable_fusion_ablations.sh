#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/nuoqi/Pure-Color/20260709_pcanet

PROPOSAL="pcanet_v30_proposal"
PROPOSAL_CKPT="models/${PROPOSAL}/${PROPOSAL}_best.pth"
COMMON=(--config experiments/v30/train_pcanet_v30.yaml --device cuda:0 --gpu-ids 0 --num-workers 0)

echo "===== WARMUP ${PROPOSAL} ====="
CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/train_pcanet_v30.py "${COMMON[@]}" --stage warmup --task-name "${PROPOSAL}"

echo "===== TEST ${PROPOSAL} CANDIDATE ====="
CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/test_pcanet_v30.py --checkpoint "${PROPOSAL_CKPT}" --task-name "${PROPOSAL}" --fusion-mode proposal --device cuda:0 --gpu-ids 0

run_joint() {
  local mode="$1"
  local safe_feature_mode="$2"
  local task="pcanet_v30_${mode}_${safe_feature_mode}"
  echo "===== JOINT ${task} ====="
  CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/train_pcanet_v30.py "${COMMON[@]}" --stage joint --fusion-mode "${mode}" --safe-feature-mode "${safe_feature_mode}" --task-name "${task}" --proposal-checkpoint "${PROPOSAL_CKPT}"
  echo "===== TEST ${task} ====="
  CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/test_pcanet_v30.py --checkpoint "models/${task}/${task}_best.pth" --task-name "${task}" --fusion-mode "${mode}" --safe-feature-mode "${safe_feature_mode}" --device cuda:0 --gpu-ids 0
}

run_joint risk_only base
run_joint safe_only base
run_joint safe_only action
run_joint risk_safe base
run_joint risk_safe action

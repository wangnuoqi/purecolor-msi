#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/nuoqi/Pure-Color/20260709_pcanet

PROPOSAL_TASK="pcanet_v30_proposal_fixed"
FINAL_TASK="pcanet_v30_risk_safe_action_fixed"
PROPOSAL_CHECKPOINT="models/${PROPOSAL_TASK}/${PROPOSAL_TASK}_best.pth"
FINAL_CHECKPOINT="models/${FINAL_TASK}/${FINAL_TASK}_best.pth"
COMMON=(
  --config experiments/v30/train_pcanet_v30.yaml
  --device cuda:0
  --gpu-ids 0
  --num-workers 0
)

echo "===== WARMUP ${PROPOSAL_TASK} ====="
CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/train_pcanet_v30.py \
  "${COMMON[@]}" \
  --stage warmup \
  --task-name "${PROPOSAL_TASK}"

echo "===== JOINT ${FINAL_TASK} ====="
CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/train_pcanet_v30.py \
  "${COMMON[@]}" \
  --stage joint \
  --fusion-mode risk_safe \
  --safe-feature-mode action \
  --task-name "${FINAL_TASK}" \
  --proposal-checkpoint "${PROPOSAL_CHECKPOINT}"

echo "===== TEST ${FINAL_TASK} ====="
CUDA_VISIBLE_DEVICES=0 python -u experiments/v30/test_pcanet_v30.py \
  --checkpoint "${FINAL_CHECKPOINT}" \
  --task-name "${FINAL_TASK}" \
  --fusion-mode risk_safe \
  --safe-feature-mode action \
  --device cuda:0 \
  --gpu-ids 0 \
  --batch-size 16 \
  --num-workers 0

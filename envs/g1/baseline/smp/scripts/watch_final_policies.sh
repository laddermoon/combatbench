#!/usr/bin/env bash
set -euo pipefail
SMP_ROOT=/data1/mono/things/combatbench/envs/g1/baseline/smp
G1_ROOT=/data1/mono/things/combatbench/envs/g1
PYTHON=$G1_ROOT/.venv/bin/python
export PYTHONPATH=$G1_ROOT:$SMP_ROOT
cd "$SMP_ROOT"
PRIOR_MODEL=runs/prior_full_200k/model_iter_0200000.pt

while [[ ! -f runs/policy_rsi_final/train_done.json || ! -f runs/policy_gsi_final/train_done.json ]]; do
  sleep 300
done

if [[ ! -f runs/policy_rsi_final/video_eval/rollout_result.json ]]; then
  CUDA_VISIBLE_DEVICES=1 "$PYTHON" scripts/rollout_policy.py \
    --checkpoint runs/policy_rsi_final/checkpoint_latest.pt \
    --prior-model "$PRIOR_MODEL" \
    --out-dir runs/policy_rsi_final/video_eval \
    --device cuda:0 --initialization rsi --steps 500 \
    > runs/policy_rsi_final/video_eval.log 2>&1 || true
fi

if [[ ! -f runs/policy_gsi_final/video_eval/rollout_result.json ]]; then
  CUDA_VISIBLE_DEVICES=7 "$PYTHON" scripts/rollout_policy.py \
    --checkpoint runs/policy_gsi_final/checkpoint_latest.pt \
    --prior-model "$PRIOR_MODEL" \
    --out-dir runs/policy_gsi_final/video_eval \
    --device cuda:0 --initialization gsi --steps 500 \
    > runs/policy_gsi_final/video_eval.log 2>&1 || true
fi

echo done > runs/final_policy_eval.done

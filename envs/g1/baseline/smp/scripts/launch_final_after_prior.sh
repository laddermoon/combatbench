#!/usr/bin/env bash
set -euo pipefail

SMP_ROOT=/data1/mono/things/combatbench/envs/g1/baseline/smp
G1_ROOT=/data1/mono/things/combatbench/envs/g1
PYTHON=$G1_ROOT/.venv/bin/python
export PYTHONPATH=$G1_ROOT:$SMP_ROOT
cd "$SMP_ROOT"

PRIOR_RUN=runs/prior_full_200k
PRIOR_MODEL=$PRIOR_RUN/model_iter_0200000.pt
while [[ ! -f "$PRIOR_RUN/train_done.json" || ! -f "$PRIOR_MODEL" ]]; do
  sleep 60
done
sleep 10

if [[ ! -f runs/prior_eval_final/eval_ddim50.json ]]; then
  mkdir -p runs/prior_eval_final
  CUDA_VISIBLE_DEVICES=2 "$PYTHON" scripts/evaluate_prior.py \
    --prior-model "$PRIOR_MODEL" \
    --device cuda:0 \
    --num-samples 256 \
    --inference-steps 50 \
    --sampler ddim \
    --out runs/prior_eval_final/eval_ddim50.json \
    --render > runs/prior_eval_final/eval_ddim50.log 2>&1 || true
fi

COMMON_ARGS=(
  --prior-model "$PRIOR_MODEL"
  --device cuda:0
  --num-envs 512
  --num-steps 32
  --num-updates 5000
  --checkpoint-interval 50
  --max-grad-norm 10
  --mimickit-exact-arch
  --action-std 0.05
  --debug-nan
)

if [[ ! -f runs/policy_rsi_final/train_done.json ]]; then
  CUDA_VISIBLE_DEVICES=2 nohup "$PYTHON" -m smp.train_policy \
    "${COMMON_ARGS[@]}" \
    --out-dir runs/policy_rsi_final \
    --initialization rsi \
    --seed 0 \
    > runs/policy_rsi_final.log 2>&1 &
  echo $! > runs/policy_rsi_final.pid
fi

if [[ ! -f runs/policy_gsi_final/train_done.json ]]; then
  CUDA_VISIBLE_DEVICES=5 nohup "$PYTHON" -m smp.train_policy \
    "${COMMON_ARGS[@]}" \
    --out-dir runs/policy_gsi_final \
    --initialization gsi \
    --seed 0 \
    --gsi-buffer-size 4096 \
    --gsi-batch-size 256 \
    --gsi-sampler ddpm \
    --gsi-inference-steps 10 \
    > runs/policy_gsi_final.log 2>&1 &
  echo $! > runs/policy_gsi_final.pid
fi

echo "final_rsi_pid=$(cat runs/policy_rsi_final.pid 2>/dev/null || echo skipped)"
echo "final_gsi_pid=$(cat runs/policy_gsi_final.pid 2>/dev/null || echo skipped)"

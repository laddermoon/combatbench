#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "usage: $0 <rsi|gsi> <gpu> <prior_model>" >&2
  exit 2
fi
NAME=$1
GPU=$2
PRIOR_MODEL=$3
SMP_ROOT=/data1/mono/things/combatbench/envs/g1/baseline/smp
G1_ROOT=/data1/mono/things/combatbench/envs/g1
PYTHON=$G1_ROOT/.venv/bin/python
export PYTHONPATH=$G1_ROOT:$SMP_ROOT
cd "$SMP_ROOT"
RUN_DIR=runs/policy_${NAME}_final
INCOMPLETE=0
while [[ ! -f "$RUN_DIR/train_done.json" ]]; do
  TRAIN_PID=""
  if [[ -f "$RUN_DIR.pid" ]]; then
    TRAIN_PID=$(cat "$RUN_DIR.pid" 2>/dev/null || true)
  elif [[ -f "runs/policy_${NAME}_final.pid" ]]; then
    TRAIN_PID=$(cat "runs/policy_${NAME}_final.pid" 2>/dev/null || true)
  fi
  if [[ -n "$TRAIN_PID" ]] && ! kill -0 "$TRAIN_PID" 2>/dev/null; then
    echo "training process $TRAIN_PID exited before train_done.json; rendering latest checkpoint as incomplete" >&2
    INCOMPLETE=1
    break
  fi
  sleep 60
done
if [[ ! -f "$RUN_DIR/video_eval/rollout_result.json" ]]; then
  CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" scripts/rollout_policy.py \
    --checkpoint "$RUN_DIR/checkpoint_latest.pt" \
    --prior-model "$PRIOR_MODEL" \
    --out-dir "$RUN_DIR/video_eval" \
    --device cuda:0 --initialization "$NAME" --steps 500 \
    > "$RUN_DIR/video_eval.log" 2>&1
fi
if [[ "$INCOMPLETE" == "1" ]]; then
  echo incomplete > "$RUN_DIR/video_eval.done"
else
  echo done > "$RUN_DIR/video_eval.done"
fi

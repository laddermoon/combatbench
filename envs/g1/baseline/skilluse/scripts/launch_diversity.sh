#!/bin/bash
# 4 进程多样性分化训练 orchestration
# 用法: bash launch_diversity.sh [run_name] [num_envs] [smoke]
set -u
cd "$(dirname "$0")"
TS=$(date +%m%d_%H%M%S)
NAME=${1:-div4_$TS}
NENVS=${2:-1024}
SMOKE=${3:-}
ROOT=runs/$NAME
mkdir -p $ROOT/sync
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
GPUS=(2 3 4 5)
for i in 0 1 2 3; do
  mkdir -p $ROOT/agent$i
  EXTRA=""
  [ -n "$SMOKE" ] && EXTRA="--smoke"
  MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup $PY train_diversity.py \
    --agent-id $i --sync-dir $ROOT/sync --run-dir $ROOT/agent$i \
    --num-envs $NENVS --device cuda:0 --lib amass_rf $EXTRA \
    > $ROOT/agent$i/train.log 2>&1 &
  echo "agent$i pid $! gpu ${GPUS[$i]}"
done
echo "run root: $ROOT"

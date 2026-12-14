#!/bin/bash
# launch_specialists.sh: 21 专员并行训练编排
# GPU 2-7(6 张),round-robin 3-4 进程/卡,同卡启动间隔 60s 错开 CUDA graph 捕获峰值
# 用法: bash launch_specialists.sh runs/spec_v1 [total_updates]

set -u
RUN_ROOT=${1:-runs/spec_v1}
TOTAL=${2:-2000}
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd "$(dirname "$0")"
mkdir -p "$RUN_ROOT/sync"

GPUS=(2 3 4 5 6 7)
for seat in $(seq 0 20); do
  gpu=${GPUS[$((seat % 6))]}
  # 同卡第 k 个进程延迟 (k*60)s
  idx=$((seat / 6))
  delay=$((idx * 60))
  echo "[launch] seat $seat -> gpu $gpu (delay ${delay}s)"
  (
    sleep $delay
    MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$gpu nohup $PY train_specialist.py \
      --agent-id $seat --sync-dir "$RUN_ROOT/sync" --run-dir "$RUN_ROOT/agent$seat" \
      --device cuda:0 --num-envs 1024 --total-updates "$TOTAL" \
      > "$RUN_ROOT/agent$seat.console.log" 2>&1
  ) &
done
echo "[launch] 21 specialists launched, sync at $RUN_ROOT/sync"

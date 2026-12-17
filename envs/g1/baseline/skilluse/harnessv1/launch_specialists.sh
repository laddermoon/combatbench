#!/bin/bash
# launch_specialists.sh: 专员并行训练编排(席位数由库动态推导)
# GPU 2-7(6 张),round-robin 分卡,同卡启动间隔 60s 错开 CUDA graph 捕获峰值
# 用法: SKILL_LIB=<库路径> SKILL_TRACKER=<tracker名> bash launch_specialists.sh runs/spec_x [total_updates] [smoke]

set -u
RUN_ROOT=${1:-runs/spec_v1}
TOTAL=${2:-2000}
SMOKE=${3:-}
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd "$(dirname "$0")"
mkdir -p "$RUN_ROOT/sync"

# 席位数 = 攻击 clip 数 + 1 防守,由库动态推导(ELITE: 13+1=14)
N_SEATS=$($PY -c "
import sys; sys.path.insert(0, '.')
from specialist_common import build_masks
masks, n_attack = build_masks()
print(n_attack + 1)
")
echo "[launch] seats: $N_SEATS (lib=$SKILL_LIB tracker=${SKILL_TRACKER:-supermimic})"

GPUS=(2 3 4 5 6 7)
LAST=$((N_SEATS - 1))
for seat in $(seq 0 $LAST); do
  gpu=${GPUS[$((seat % 6))]}
  idx=$((seat / 6))
  delay=$((idx * 60))
  echo "[launch] seat $seat -> gpu $gpu (delay ${delay}s)"
  (
    sleep $delay
    MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$gpu nohup $PY train_specialist.py \
      --agent-id $seat --sync-dir "$RUN_ROOT/sync" --run-dir "$RUN_ROOT/agent$seat" \
      --device cuda:0 --num-envs 1024 --total-updates "$TOTAL" $SMOKE \
      > "$RUN_ROOT/agent$seat.console.log" 2>&1
  ) &
done
echo "[launch] $N_SEATS specialists launched, sync at $RUN_ROOT/sync"

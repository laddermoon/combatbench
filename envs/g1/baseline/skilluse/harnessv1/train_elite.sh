#!/bin/bash
# train_elite.sh —— ELITE 库端到端训练总控: 给一个 tracker,出最终元策略
#
# 用法: bash train_elite.sh <tracker名> <run_root> [total_updates] [--smoke]
#   例: bash train_elite.sh supermimic runs/elite_sm1 2000
#       bash train_elite.sh cordev runs/elite_smoke 4 --smoke
#
# 流程:
#   1. ELITE 库构建(幂等,已存在且完整则跳过)
#   2. 阶段一: 14 专员并行训练(GPU2-7,快照同步)——后台编排,等待全部完成
#   3. 阶段二: 元策略训练(冻结专员,N选1)
#   4. 产出: <run_root>/meta/final 即最终策略 checkpoint
#
# 环境变量(自动导出,全链路消费): SKILL_LIB / SKILL_TRACKER

set -u
TRACKER=${1:?usage: bash train_elite.sh <tracker> <run_root> [total_updates] [--smoke]}
RUN_ROOT=${2:?run_root required}
TOTAL=${3:-2000}
SMOKE=${4:-}
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd "$(dirname "$0")"

export SKILL_LIB=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite
export SKILL_TRACKER=$TRACKER

echo "== [1/4] ELITE 库构建 =="
if [ -f "$SKILL_LIB/anchor_info.json" ] && [ -f "$SKILL_LIB/clips_meta.json" ]; then
  echo "  已存在,跳过(删除 $SKILL_LIB 可强制重建)"
else
  $PY ../data/build_library_elite.py || exit 1
fi

echo "== [2/4] 阶段一: 专员训练 =="
SMOKE_FLAG=""
[ -n "$SMOKE" ] && SMOKE_FLAG="--smoke"
bash launch_specialists.sh "$RUN_ROOT/spec" "$TOTAL" "$SMOKE_FLAG"

# 等待全部专员产出 final_policy.pt(轮询,10min 无进展报警不退出)
N_SEATS=$($PY -c "
import sys; sys.path.insert(0, '.')
from specialist_common import build_masks
print(build_masks()[1] + 1)")
echo "[wait] 等待 $N_SEATS 个专员完成(final_policy.pt)..."
while true; do
  done_n=0
  for seat in $(seq 0 $((N_SEATS - 1))); do
    [ -f "$RUN_ROOT/spec/agent$seat/final_policy.pt" ] && done_n=$((done_n + 1))
  done
  echo "[wait] $done_n/$N_SEATS 完成 $(date +%H:%M)"
  [ "$done_n" -ge "$N_SEATS" ] && break
  # 全部进程消失且未齐 = 有专员崩溃,报错退出
  alive=$(ps aux | grep "train_specialist.py" | grep -v grep | wc -l)
  if [ "$alive" -eq 0 ]; then
    echo "[error] 训练进程全部消失但 only $done_n/$N_SEATS 完成——查 agent*.console.log"
    exit 1
  fi
  sleep 300
done

echo "== [3/4] 阶段二: 元策略训练 =="
META_UPDATES=$TOTAL
[ -n "$SMOKE" ] && META_UPDATES=4
MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=2 $PY train_meta_spec.py \
  --run-dir "$RUN_ROOT/meta" --spec-root "$RUN_ROOT/spec" \
  --device cuda:0 --num-envs 1024 --total-updates "$META_UPDATES" \
  > "$RUN_ROOT/meta.console.log" 2>&1 || { echo "[error] meta 训练失败,查 meta.console.log"; exit 1; }

echo "== [4/4] 完成 =="
echo "最终策略: $RUN_ROOT/meta/(最新 u*.pt)"
echo "评估: $PY meta_spec_eval.py --run-dir $RUN_ROOT/meta --spec-root $RUN_ROOT/spec"

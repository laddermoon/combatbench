#!/bin/bash
# eval_league.sh — League 训练结果的标准四段评估链(正确并行架构)。
#
# 用法: bash eval_league.sh <run_root> [--gpus 0,2,3,4,5,6,7]
#
# 架构:
#   [A] 分层评估(42对手)+elite 参照:首 GPU 串行(~40-60min,meta 相关必须按序)
#   [B] 参照曲线:按 gen 切片到所有给定 GPU 并行(224 版本,~60-90min vs 串行 4-6h)
#   [C] 27 视频矩阵:分层完成后,在首 GPU 跑
#   产出: <run_root>/eval/ 下 meta_eval.json meta_vs_elite_sm1.json ref_curve_*.csv
#         ref_curve_merged.csv videos_final_matrix/ chain.log
# tracker 全部由 league_config.json 自动检测,任意 tracker 训练结果开箱即用。
set -u

if [ $# -lt 1 ]; then
  echo "usage: bash eval_league.sh <run_root> [--gpus csv]" >&2; exit 2
fi
RUN_ROOT=$1; shift
GPUS_CSV="0"
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS_CSV=${2:?--gpus needs value}; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
# run_root 归一化为绝对路径(stage C 会 cd 到 viz 目录,相对路径会断)
if [ -d "$RUN_ROOT" ]; then
  RUN_ROOT=$(cd "$RUN_ROOT" && pwd)
elif [ ! -d "$RUN_ROOT" ]; then
  echo "[error] run_root 不存在: $RUN_ROOT" >&2; exit 2
fi
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
EV="$RUN_ROOT/eval"
mkdir -p "$EV/logs"
export MUJOCO_GL=osmesa

# V1.2: 从 league_config.json 自动检测续播偏置 q,评估与训练世界一致性。
CONT_BIAS=$("$PY" - "$RUN_ROOT/league_config.json" <<'PYCB' 2>/dev/null || echo 0.0
import json, sys
try:
    print(json.load(open(sys.argv[1])).get('cont_bias', 0.0))
except Exception:
    print(0.0)
PYCB
)
export G1_CONT_BIAS="$CONT_BIAS"
echo "[config] cont_bias=$CONT_BIAS" | tee -a "$EV/chain.log"

IFS=',' read -ra GPU_LIST <<< "$GPUS_CSV"
N_GPUS=${#GPU_LIST[@]}
MAIN_GPU=${GPU_LIST[0]}

echo "== eval_league 启动 $(date +%H:%M:%S) run=$RUN_ROOT gpus=$GPUS_CSV ==" | tee -a "$EV/chain.log"

# ---- [A] 分层 + elite(首 GPU 串行) ----
(
  export CUDA_VISIBLE_DEVICES=$MAIN_GPU
  echo "== [A1] stratified $(date +%H:%M:%S) ==" >> "$EV/chain.log"
  "$PY" meta_spec_eval.py --league-root "$RUN_ROOT" --nenv 64 --macros 300 --seed 0 \
    --out-prefix "$EV/meta_eval" > "$EV/logs/meta_eval.log" 2>&1
  echo "[A1] rc=$? $(date +%H:%M:%S)" >> "$EV/chain.log"
  "$PY" meta_spec_eval.py --league-root "$RUN_ROOT" --elite-opponents 13,12,4,10 --nenv 64 --macros 300 --seed 0 \
    --out-prefix "$EV/meta_vs_elite_sm1" > "$EV/logs/meta_vs_elite.log" 2>&1
  echo "[A2] elite rc=$? $(date +%H:%M:%S)" >> "$EV/chain.log"
  touch "$EV/.stage_a_done"
) &

# ---- [B] 参照曲线分片(gen 轮转分配到所有 GPU) ----
(
  # gen 1..16 轮转分配到 N 个 GPU
  declare -a SHARD_GENS
  for i in $(seq 0 $((N_GPUS - 1))); do SHARD_GENS[$i]=""; done
  for g in $(seq 1 16); do
    idx=$(( (g - 1) % N_GPUS ))
    if [ -z "${SHARD_GENS[$idx]}" ]; then SHARD_GENS[$idx]="$g"; else SHARD_GENS[$idx]="${SHARD_GENS[$idx]},$g"; fi
  done
  echo "== [B] ref shards: ${SHARD_GENS[*]} $(date +%H:%M:%S) ==" >> "$EV/chain.log"
  for i in $(seq 0 $((N_GPUS - 1))); do
    (
      export CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]}
      "$PY" league_ref_eval.py --sync-dir "$RUN_ROOT/sync" --nenv 64 --macros 300 \
        --gens "${SHARD_GENS[$i]}" --out-prefix "$EV/ref_curve_s$i" \
        > "$EV/logs/ref_s$i.log" 2>&1
      echo "[B$s$i] rc=$? $(date +%H:%M:%S)" >> "$EV/chain.log"
    ) &
  done
  wait
  # 合并分片 CSV(行拼接;per-shard png 各自可用,合并 png 由分析脚本负责)
  "$PY" - "$EV" <<'PYEOF'
import csv, sys
from pathlib import Path
ev = Path(sys.argv[1])
rows = []
for p in sorted(ev.glob('ref_curve_s*.csv')):
    with open(p) as f:
        rows.extend(csv.DictReader(f))
if rows:
    out = ev / 'ref_curve_merged.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print(f'[merge] {len(rows)} rows -> {out}', flush=True)
PYEOF
  touch "$EV/.stage_b_done"
) &

# ---- [C] 视频矩阵(等分层完成) ----
(
  while [ ! -f "$EV/meta_eval.json" ]; do sleep 30; done
  (
    export CUDA_VISIBLE_DEVICES=$MAIN_GPU
    cd "$HERE/../viz"
    "$PY" viz_league_final_matrix.py --run-dir "$RUN_ROOT" --workers 4 --steps 300 \
      > "$EV/logs/video_matrix.log" 2>&1
    echo "[C] video rc=$? $(date +%H:%M:%S)" >> "$EV/chain.log"
  )
  touch "$EV/.stage_c_done"
) &

wait
echo "== eval_league ALL DONE $(date +%H:%M:%S) ==" | tee -a "$EV/chain.log"

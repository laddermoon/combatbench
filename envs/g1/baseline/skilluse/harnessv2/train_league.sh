#!/bin/bash
# train_league.sh —— League 代际训练端到端编排(V2.1): 13 攻击专员 + 1 防守专员,无 meta
#
# 用法:
#   bash train_league.sh <tracker> <run_root> [--gpus 0,2,3,4,5,6,7] [--smoke]
#   可选: [--seed N] [--seats 0,5,9] [--def-dist-ref X] [--def-escape-warmup N] [--theta X] [--attack-w-taken X]
#   --seats: C8 攻击席位子集(逗号分隔,防守席自动追加);缺省 = 全部 13 攻击席。
#
# --smoke: 专员 G=3/ΔU=2/num_envs=64,用于全链路冒烟。

set -u
if [ $# -lt 2 ]; then
  echo "usage: bash train_league.sh <tracker> <run_root> [--gpus 0,2,3,4,5,6,7] [--smoke] [--seed N] [--def-dist-ref X] [--def-escape-warmup N] [--theta X] [--attack-w-taken X]" >&2
  exit 2
fi
TRACKER=$1
RUN_ROOT=$2
shift 2
GPUS_CSV="0,2,3,4,5,6,7"
SMOKE=0
DEF_DIST_REF="1.1994"
DEF_ESCAPE_WARMUP="4"
SEED="0"
SEATS_CSV=""
THETA=""
ATTACK_W_DEALT="100"
ATTACK_W_TAKEN="50"
META_W_DEALT="100"
META_W_TAKEN="100"
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus)
      GPUS_CSV=${2:?--gpus needs value}; shift 2 ;;
    --smoke)
      SMOKE=1; shift ;;
    --def-dist-ref)
      DEF_DIST_REF=${2:?--def-dist-ref needs value}; shift 2 ;;
    --def-escape-warmup)
      DEF_ESCAPE_WARMUP=${2:?--def-escape-warmup needs value}; shift 2 ;;
    --seed)
      SEED=${2:?--seed needs value}; shift 2 ;;
    --seats)
      SEATS_CSV=${2:?--seats needs value}; shift 2 ;;
    --theta)
      THETA=${2:?--theta needs value}; shift 2 ;;
    --attack-w-dealt)
      ATTACK_W_DEALT=${2:?--attack-w-dealt needs value}; shift 2 ;;
    --attack-w-taken)
      ATTACK_W_TAKEN=${2:?--attack-w-taken needs value}; shift 2 ;;
    --meta-w-dealt)
      META_W_DEALT=${2:?--meta-w-dealt needs value}; shift 2 ;;
    --meta-w-taken)
      META_W_TAKEN=${2:?--meta-w-taken needs value}; shift 2 ;;
    *)
      echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd "$(dirname "$0")" || exit 1

export SKILL_LIB=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite
export SKILL_TRACKER=$TRACKER

echo "== [1/4] ELITE 库构建 =="
if [ -f "$SKILL_LIB/anchor_info.json" ] && [ -f "$SKILL_LIB/clips_meta.json" ]; then
  echo "  已存在,跳过(删除 $SKILL_LIB 可强制重建)"
else
  $PY ../data/build_library_elite.py || exit 1
fi

# C8:席位列表 = 攻击子集(或全部)+ 防守席。SEAT_LIST 为 bash 数组,元素即全局席位 id。
read -r -a SEAT_LIST <<< "$(SEATS_CSV="$SEATS_CSV" $PY - <<'PY'
import os, sys
sys.path.insert(0, '.')
from specialist_common import build_masks
n_attack = build_masks()[1]
csv = os.environ.get('SEATS_CSV', '').strip()
if csv:
    atk = sorted({int(x) for x in csv.split(',') if x.strip()})
    if not atk or min(atk) < 0 or max(atk) >= n_attack:
        raise SystemExit(f'--seats 越界或为空: {csv}(n_attack={n_attack})')
else:
    atk = list(range(n_attack))
print(' '.join(str(s) for s in atk + [n_attack]))
PY
)"
[ -z "${SEAT_LIST[*]}" ] && { echo "[error] 席位列表为空" >&2; exit 2; }
N_SEATS=${#SEAT_LIST[@]}
IFS=',' read -r -a GPU_LIST <<< "$GPUS_CSV"
N_GPUS=${#GPU_LIST[@]}
if [ "$N_GPUS" -le 0 ]; then
  echo "[error] --gpus 为空" >&2; exit 2
fi

echo "== [2/4] 专员 League 训练: seats=$N_SEATS gpus=$GPUS_CSV seats_list=${SEAT_LIST[*]} =="
SYNC_DIR="$RUN_ROOT/sync"
mkdir -p "$SYNC_DIR" "$RUN_ROOT/spec"
if [ -f "$SYNC_DIR/ABORT" ]; then
  echo "[error] $SYNC_DIR/ABORT 已存在;请换 run_root 或人工清理后再跑" >&2
  exit 2
fi
# 防止复用 run_root 时监控把上一轮 final_policy 当成本轮完成。
if compgen -G "$RUN_ROOT/spec/agent*/final_policy.pt" > /dev/null; then
  echo "[error] $RUN_ROOT/spec 下已存在 final_policy.pt;train_league.sh 只支持干净 run_root(续跑请用 train_league_specialist.py --resume-gen)" >&2
  exit 2
fi
PIDS_FILE="$RUN_ROOT/pids.txt"
: > "$PIDS_FILE"


NUM_ENVS=1024
GEN_COUNT=16
UPDATES_PER_GEN=50
META_ENVS=1024
META_TOTAL=1000
EXTRA_SMOKE=()
if [ "$SMOKE" -eq 1 ]; then
  NUM_ENVS=64
  GEN_COUNT=3
  UPDATES_PER_GEN=2
  META_ENVS=64
  META_TOTAL=4
  EXTRA_SMOKE+=(--smoke)
fi
# 运行元数据:tracker/seed/规模等写进 run_root,供下游评估/视频脚本自动检测,
# 使 viz/eval 工具对任意 tracker 开箱即用,无需调用方手工指定。
GIT_COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)
TRACKER="$TRACKER" RUN_ROOT="$RUN_ROOT" SEED="$SEED" GEN_COUNT="$GEN_COUNT" \
UPDATES_PER_GEN="$UPDATES_PER_GEN" NUM_ENVS="$NUM_ENVS" META_TOTAL="$META_TOTAL" \
META_ENVS="$META_ENVS" DEF_DIST_REF="$DEF_DIST_REF" DEF_ESCAPE_WARMUP="$DEF_ESCAPE_WARMUP" \
THETA="${THETA:-default0.0287304}" SMOKE="$SMOKE" GPUS_CSV="$GPUS_CSV" GIT_COMMIT="$GIT_COMMIT" SEATLIST_ENV="${SEAT_LIST[*]}" \
ATTACK_W_DEALT="$ATTACK_W_DEALT" ATTACK_W_TAKEN="$ATTACK_W_TAKEN" META_W_DEALT="$META_W_DEALT" META_W_TAKEN="$META_W_TAKEN" \
$PY - <<'PYCFG' || echo "[warn] league_config.json 写入失败(不影响训练)" >&2
import json, os, time
cfg = {
    'tracker': os.environ['TRACKER'],
    'seat_list': os.environ.get('SEATLIST_ENV', ''),
    'seed': int(os.environ['SEED']),
    'gen_count': int(os.environ['GEN_COUNT']),
    'updates_per_gen': int(os.environ['UPDATES_PER_GEN']),
    'num_envs': int(os.environ['NUM_ENVS']),
    'meta_total_updates': int(os.environ['META_TOTAL']),
    'meta_num_envs': int(os.environ['META_ENVS']),
    'def_dist_ref': float(os.environ['DEF_DIST_REF']),
    'def_escape_warmup': int(os.environ['DEF_ESCAPE_WARMUP']),
    'theta': os.environ['THETA'],
    'attack_w_dealt': float(os.environ['ATTACK_W_DEALT']),
    'attack_w_taken': float(os.environ['ATTACK_W_TAKEN']),
    'meta_w_dealt': float(os.environ['META_W_DEALT']),
    'meta_w_taken': float(os.environ['META_W_TAKEN']),
    'smoke': bool(int(os.environ['SMOKE'])),
    'gpus': os.environ['GPUS_CSV'],
    'git_commit': os.environ['GIT_COMMIT'],
    'start_time': time.strftime('%Y-%m-%d %H:%M:%S'),
}
path = os.path.join(os.environ['RUN_ROOT'], 'league_config.json')
with open(path, 'w') as f:
    json.dump(cfg, f, indent=1, sort_keys=True)
print(f'[config] {path}: tracker={cfg["tracker"]} seed={cfg["seed"]}')
PYCFG

EXTRA_ARGS=()
if [ -n "$DEF_DIST_REF" ]; then
  EXTRA_ARGS+=(--def-dist-ref "$DEF_DIST_REF")
fi
if [ -n "$DEF_ESCAPE_WARMUP" ]; then
  EXTRA_ARGS+=(--def-escape-warmup "$DEF_ESCAPE_WARMUP")
fi
EXTRA_ARGS+=(--seed "$SEED")
EXTRA_ARGS+=(--attack-w-dealt "$ATTACK_W_DEALT" --attack-w-taken "$ATTACK_W_TAKEN")
if [ -n "$THETA" ]; then
  EXTRA_ARGS+=(--theta "$THETA")
fi

# C8:席位按顺序铺到 GPU(i % N_GPUS),每批 N_GPUS 个,批间 60s 错开 CUDA graph 捕获。
# 席位 < GPU 数时剩余 GPU 空闲(不再要求整除);席位 > GPU 数时后批叠加到同卡。
SEATLIST_CSV=$(IFS=,; echo "${SEAT_LIST[*]}")
nbatch=$(( (N_SEATS + N_GPUS - 1) / N_GPUS ))
for batch in $(seq 0 $((nbatch - 1))); do
  for gpu_idx in $(seq 0 $((N_GPUS - 1))); do
    i=$((batch * N_GPUS + gpu_idx))
    [ "$i" -ge "$N_SEATS" ] && break
    seat=${SEAT_LIST[$i]}
    gpu=${GPU_LIST[$gpu_idx]}
    log="$RUN_ROOT/spec/agent$seat.console.log"
    mkdir -p "$RUN_ROOT/spec/agent$seat"
    echo "[launch] seat $seat -> gpu $gpu (batch $batch) pid pending"
    MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$gpu "$PY" train_league_specialist.py \
      --agent-id "$seat" --sync-dir "$SYNC_DIR" --run-dir "$RUN_ROOT/spec/agent$seat" \
      --device cuda:0 --num-envs "$NUM_ENVS" \
      --gen-count "$GEN_COUNT" --updates-per-gen "$UPDATES_PER_GEN" \
      --seat-list "$SEATLIST_CSV" \
      "${EXTRA_SMOKE[@]}" "${EXTRA_ARGS[@]}" \
      > "$log" 2>&1 &
    pid=$!
    echo "$pid $seat $gpu" >> "$PIDS_FILE"
    echo "[launch] seat $seat -> gpu $gpu pid $pid"
  done
  if [ "$batch" -lt $((nbatch - 1)) ]; then
    echo "[launch] 等待 60s 错开同卡 CUDA graph 捕获..."
    sleep 60
  fi
done

echo "== [3/4] 监控专员进程(pids: $PIDS_FILE) =="
while true; do
  all_final=1
  failure=0
  fail_pid=""
  fail_seat=""
  fail_log=""
  while read -r pid seat gpu; do
    [ -z "${pid:-}" ] && continue
    final="$RUN_ROOT/spec/agent$seat/final_policy.pt"
    if [ ! -f "$final" ]; then
      all_final=0
      stat=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ')
      if [ -z "$stat" ] || [[ "$stat" == Z* ]]; then
        failure=1
        fail_pid=$pid
        fail_seat=$seat
        fail_log="$RUN_ROOT/spec/agent$seat.console.log"
        break
      fi
    fi
  done < "$PIDS_FILE"

  if [ "$failure" -eq 1 ]; then
    echo "[error] seat $fail_seat pid $fail_pid 已退出且 final_policy.pt 不存在;全局 ABORT" >&2
    touch "$SYNC_DIR/ABORT"
    while read -r pid seat gpu; do
      [ -z "${pid:-}" ] && continue
      stat=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ')
      if [ -n "$stat" ] && [[ "$stat" != Z* ]]; then
        kill "$pid" 2>/dev/null || true
        echo "[abort] killed seat $seat pid $pid" >&2
      fi
    done < "$PIDS_FILE"
    echo "----- tail $fail_log -----" >&2
    tail -80 "$fail_log" >&2 || true
    exit 1
  fi
  if [ "$all_final" -eq 1 ]; then
    echo "[monitor] 全部 $N_SEATS 个专员 final_policy.pt 就绪"
    break
  fi
  done_n=0
  for seat in "${SEAT_LIST[@]}"; do
    [ -f "$RUN_ROOT/spec/agent$seat/final_policy.pt" ] && done_n=$((done_n + 1))
  done
  echo "[monitor] $done_n/$N_SEATS 完成 $(date +%H:%M:%S)"
  sleep 10
done

echo "== 完成(V2.1:无 meta 阶段,SPEC_V2_1 §1)=="
echo "13 攻击专员 + 1 防守专员 final_policy 就绪:"
for i in $(seq 0 $((N_SEATS-1))); do
  echo "  $RUN_ROOT/spec/agent$i/final_policy.pt"
done
echo "跨 tracker 对比评估:用 A 的攻击者打 B 的防守者,反之亦然(per-robot tracker 评估基建待定)"

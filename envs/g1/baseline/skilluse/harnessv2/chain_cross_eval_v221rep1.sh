#!/bin/bash
# chain_cross_eval_v221rep1.sh — V2.2.1 rep1(seed=1 复现)跨 tracker 攻防对战评估
#
# 流程:自动轮询等待 chain_v22_all.sh 的 5 个 tracker 训练全部完成 → 对全部 (攻击X × 防守Y,含 X==Y 自对战)
# 配对做 stats(16 固定种子 env × 13 席位)+ video(1 env,13 席位各一段 15s)→ 汇总矩阵。
# 8 张卡各一个 worker,配对按序号轮转分配。可断点续跑:已有 stats.json + 13 个 mp4 的配对自动跳过。
#
# 用法:  setsid nohup bash chain_cross_eval.sh > /dev/null 2>&1 < /dev/null &
set -u
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
OUT=runs/cross_eval_v2_2_1rep1
CHAIN_LOG=runs/chain_v221_rep1.log
LOG=$OUT/chain_cross_eval.log
mkdir -p "$OUT/pairs" "$OUT/videos" "$OUT/logs"
log() { echo "[xeval] $(date '+%F %T') $*" | tee -a "$LOG"; }

# tracker 名 -> league run 目录(顺序固定)
TRACKERS=(supermimic holomotion-v1-5-0 pintracker-l sonic-original heft)
declare -A RUN=(
  [supermimic]=runs/league_v2_2_1rep1_supermimic
  [holomotion-v1-5-0]=runs/league_v2_2_1rep1_holomotion
  [pintracker-l]=runs/league_v2_2_1rep1_pintracker
  [sonic-original]=runs/league_v2_2_1rep1_sonic
  [heft]=runs/league_v2_2_1rep1_heft
)
n_final() { ls "$1"/spec/agent*/final_policy.pt 2>/dev/null | wc -l; }

# ---------- 1) 等待全部训练结束 ----------
log "等待训练链完成(轮询 $CHAIN_LOG 与各 run 的 final_policy.pt)"
while true; do
  ready=0; msg=""
  for t in "${TRACKERS[@]}"; do
    c=$(n_final "${RUN[$t]}"); msg="$msg $t=$c/14"
    [ "$c" -ge 14 ] && ready=$((ready + 1))
  done
  if [ "$ready" -eq "${#TRACKERS[@]}" ]; then log "全部 ${ready} 个 tracker 训练完成:$msg"; break; fi
  if grep -q "ALL DONE" "$CHAIN_LOG" 2>/dev/null; then
    log "训练链已结束但有 tracker 未满 14 席位($msg),将只评估完整的 tracker"; break
  fi
  log "等待中:$msg"
  sleep 120
done

AVAIL=()
for t in "${TRACKERS[@]}"; do
  if [ "$(n_final "${RUN[$t]}")" -ge 14 ]; then AVAIL+=("$t"); else log "WARNING: 跳过 $t(final_policy 不足 14)"; fi
done
[ "${#AVAIL[@]}" -ge 1 ] || { log "ERROR: 没有可评估的 tracker"; exit 1; }

# ---------- 2) 构造配对并分发到 8 张卡 ----------
PAIRS=()
for a in "${AVAIL[@]}"; do for d in "${AVAIL[@]}"; do PAIRS+=("$a|$d"); done; done
log "配对数 ${#PAIRS[@]}:${AVAIL[*]}(含自对战)"

run_pair() {   # $1=gpu $2=atk $3=def
  local gpu=$1 a=$2 d=$3
  local name="${a}__vs__${d}"
  local pdir="$OUT/pairs/$name" vdir="$OUT/videos/$name"
  mkdir -p "$pdir"
  if [ ! -f "$pdir/stats.json" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY cross_eval_v22.py --mode stats --atk-tracker "$a" --def-tracker "$d" \
      --atk-run "${RUN[$a]}" --def-run "${RUN[$d]}" --nenv 16 --macros 300 --out "$pdir/stats.json" \
      > "$OUT/logs/${name}.stats.log" 2>&1
    log "gpu$gpu stats $name rc=$?"
  fi
  if [ "$(ls "$vdir"/seat*.mp4 2>/dev/null | wc -l)" -lt 13 ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY cross_eval_v22.py --mode video --atk-tracker "$a" --def-tracker "$d" \
      --atk-run "${RUN[$a]}" --def-run "${RUN[$d]}" --macros 300 --out "$vdir" \
      > "$OUT/logs/${name}.video.log" 2>&1
    log "gpu$gpu video $name rc=$?"
  fi
}

worker() {     # $1=gpu
  local gpu=$1 i
  for ((i = gpu; i < ${#PAIRS[@]}; i += 8)); do
    IFS='|' read -r a d <<< "${PAIRS[$i]}"
    run_pair "$gpu" "$a" "$d"
  done
}
for g in 0 1 2 3 4 5 6 7; do worker "$g" & done
wait
log "全部 worker 完成"

# ---------- 3) 汇总 ----------
$PY aggregate_cross_eval.py --root "$OUT" >> "$LOG" 2>&1
log "ALL DONE -> $OUT/summary.md"

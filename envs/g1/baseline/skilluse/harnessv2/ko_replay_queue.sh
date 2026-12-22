#!/bin/bash
# GPU7 串行 KO 录制队列:选 KO 数最高且类型多样的 4 个组合
set -u
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
LOG=runs/ko_replay/queue.log
mkdir -p runs/ko_replay
run() {  # $1 atk $2 def $3 atk_run $4 def_run $5 seat
  echo "[koq] $(date '+%T') start $1 vs $2 seat$5" >> "$LOG"
  CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=osmesa $PY render_ko_replay.py \
    --atk-tracker "$1" --def-tracker "$2" --atk-run "$3" --def-run "$4" \
    --seat "$5" --out "runs/ko_replay/$1__vs__${2}__seat$5" >> "$LOG" 2>&1
  echo "[koq] $(date '+%T') end rc=$? $1 vs $2 seat$5" >> "$LOG"
}
run holomotion-v1-5-0 holomotion-v1-5-0 runs/league_v2_2_1_holomotion runs/league_v2_2_1_holomotion 7
run supermimic sonic-original runs/league_v2_2_1_supermimic runs/league_v2_2_1_sonic 6
run heft supermimic runs/league_v2_2_1_heft runs/league_v2_2_1_supermimic 8
run holomotion-v1-5-0 sonic-original runs/league_v2_2_1_holomotion runs/league_v2_2_1_sonic 11
echo "[koq] $(date '+%T') ALL DONE" >> "$LOG"

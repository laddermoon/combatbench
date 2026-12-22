#!/bin/bash
# chain_v222.sh — V2.2.2 全量训练链(连续回合/五层计分/倒地±20/原地重置)
# 与 V2.2.1 差异:代码语义已进 main;seed=0 默认;run 目录 league_v2_2_2_<tag>。
set -u
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2
LOG=runs/chain_v222.log
echo "[chain] $(date '+%F %T') chain start (V2.2.2)" >> "$LOG"
for spec in "supermimic supermimic" "holomotion-v1-5-0 holomotion" "pintracker-l pintracker" "sonic-original sonic" "heft heft"; do
  tracker="${spec%% *}"; tag="${spec##* }"
  root="runs/league_v2_2_2_${tag}"
  echo "[chain] $(date '+%F %T') start $tracker -> $root" >> "$LOG"
  bash train_league.sh "$tracker" "$root" --gpus 0,1,2,3,4,5,6 >> "$LOG" 2>&1
  n=$(ls "$root"/spec/agent*/final_policy.pt 2>/dev/null | wc -l)
  echo "[chain] $(date '+%F %T') end $tracker final=$n/14" >> "$LOG"
done
echo "[chain] $(date '+%F %T') ALL DONE" >> "$LOG"

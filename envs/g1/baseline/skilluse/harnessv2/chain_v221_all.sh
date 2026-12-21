#!/bin/bash
# chain_v221_all.sh — V2.2.1 其余 4 个 tracker 的 league 训练链(无人值守)
# r2(防守者塑形放宽)统一重跑 5 个 tracker,r1 的 supermimic 已归档为 league_v2_2_1r1_supermimic。
#   supermimic → holomotion-v1-5-0 → pintracker-l → sonic-original → heft
# train_league.sh 自带监控,14 席位完成后才返回,天然串行;单 run 失败不阻塞后续。
set -u
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2
LOG=runs/chain_v221_all.log
echo "[chain] $(date '+%F %T') chain start" >> "$LOG"
for spec in "supermimic supermimic" "holomotion-v1-5-0 holomotion" "pintracker-l pintracker" "sonic-original sonic" "heft heft"; do
  tracker="${spec%% *}"; tag="${spec##* }"
  root="runs/league_v2_2_1_${tag}"
  echo "[chain] $(date '+%F %T') start $tracker -> $root" >> "$LOG"
  bash train_league.sh "$tracker" "$root" --gpus 0,1,2,3,4,5,6 >> "$LOG" 2>&1
  n=$(ls "$root"/spec/agent*/final_policy.pt 2>/dev/null | wc -l)
  echo "[chain] $(date '+%F %T') end $tracker final=$n/14" >> "$LOG"
done
echo "[chain] $(date '+%F %T') ALL DONE" >> "$LOG"

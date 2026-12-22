#!/bin/bash
# chain_v221_rep1.sh — V2.2.1 全量复现链(seed=1,统计复现性检验)
# 与 chain_v221_all.sh 唯一差异:run 目录加 rep1 后缀、--seed 1(席位种子 = 1 + agent_id*101)。
set -u
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2
LOG=runs/chain_v221_rep1.log
echo "[chain] $(date '+%F %T') chain start (seed=1 replication)" >> "$LOG"
for spec in "supermimic supermimic" "holomotion-v1-5-0 holomotion" "pintracker-l pintracker" "sonic-original sonic" "heft heft"; do
  tracker="${spec%% *}"; tag="${spec##* }"
  root="runs/league_v2_2_1rep1_${tag}"
  echo "[chain] $(date '+%F %T') start $tracker -> $root" >> "$LOG"
  bash train_league.sh "$tracker" "$root" --gpus 0,1,2,3,4,5,6 --seed 1 >> "$LOG" 2>&1
  n=$(ls "$root"/spec/agent*/final_policy.pt 2>/dev/null | wc -l)
  echo "[chain] $(date '+%F %T') end $tracker final=$n/14" >> "$LOG"
done
echo "[chain] $(date '+%F %T') ALL DONE" >> "$LOG"

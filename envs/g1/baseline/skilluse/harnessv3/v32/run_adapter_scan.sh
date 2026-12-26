#!/bin/bash
# SkillAdapter 生产扫描:13 攻击 clip × 5 GPU(2-6),槽位空出即补
# 协议:2048 envs × 16 steps × 100 updates,冻结 16 靶池,seed 0
H=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd $H
mkdir -p v32/adapters

CLIPS=(
  accad_m2ma_kicks_g11_roundhouse_leading_right
  accad_m2ma_kicks_g16_double_kick
  accad_m2ma_kicks_g18_push_kick_right
  accad_m2ma_kicks_g3_front_kick
  accad_m2ma_kicks_g3_sidekick_leading_right
  accad_m2ma_kicks_g5_back_kick
  accad_m2ma_kicks_g8_roundhouse_left
  accad_m2ma_punches_e12_backfist_right
  accad_m2ma_punches_e15_body_jab_right
  accad_m2ma_punches_e2_jab_right
  accad_m2ma_punches_e3_cross_left
  accad_m2ma_punches_e5_hook_left
  accad_m2ma_punches_e6_hook_right
)
GPUS=(0 1 2 3 4 5 6)
declare -A GPU_PID
for g in "${GPUS[@]}"; do GPU_PID[$g]=0; done

for clip in "${CLIPS[@]}"; do
  # 跳过已完成的(jab 验证跑复用)
  short=$($PY -c "
import sys; sys.path.insert(0,'v32')
from runtime.strike import ATTACK_CLIPS
print(ATTACK_CLIPS['$clip']['short'])")
  while :; do
    free_gpu=-1
    for g in "${GPUS[@]}"; do
      if [ "${GPU_PID[$g]}" = "0" ]; then free_gpu=$g; break; fi
    done
    [ $free_gpu -ge 0 ] && break
    sleep 30
    for g in "${GPUS[@]}"; do
      if [ "${GPU_PID[$g]}" != "0" ]; then
        kill -0 ${GPU_PID[$g]} 2>/dev/null || GPU_PID[$g]=0
      fi
    done
  done
  out=v32/adapters/adp300_${short}_s0
  CUDA_VISIBLE_DEVICES=$free_gpu nohup $PY v32/train_skill_adapter.py \
    --attack-clip $clip --seed 0 --num-envs 2048 --num-steps 16 --num-updates 300 \
    --device cuda:0 --out-dir $out > v32/adapter300_${short}.log 2>&1 &
  GPU_PID[$free_gpu]=$!
  echo "[scan] launched $short on cuda:$free_gpu pid $!"
  sleep 5
done
while :; do
  alldone=1
  for g in "${GPUS[@]}"; do
    if [ "${GPU_PID[$g]}" != "0" ]; then
      if kill -0 ${GPU_PID[$g]} 2>/dev/null; then alldone=0; else GPU_PID[$g]=0; fi
    fi
  done
  [ $alldone = "1" ] && break
  sleep 30
done
echo "[scan] ALL DONE"

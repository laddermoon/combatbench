#!/bin/bash
# 靶子池全量训练 v2(随机截断协议):16 任务 × 7 GPU(0-6),槽位空出即补
H=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd $H
mkdir -p v32/targets

declare -A GPU_PID
for g in 0 1 2 3 4 5 6; do GPU_PID[$g]=0; done

jobs=()
for s in 0 1 2 3 4 5 6 7; do jobs+=("rs $s"); done
for s in 0 1 2 3 4 5 6 7; do jobs+=("ls $s"); done

for job in "${jobs[@]}"; do
  read stance seed <<< "$job"
  while :; do
    free_gpu=-1
    for g in 0 1 2 3 4 5 6; do
      if [ "${GPU_PID[$g]}" = "0" ]; then free_gpu=$g; break; fi
    done
    [ $free_gpu -ge 0 ] && break
    sleep 20
    for g in 0 1 2 3 4 5 6; do
      if [ "${GPU_PID[$g]}" != "0" ]; then
        kill -0 ${GPU_PID[$g]} 2>/dev/null || GPU_PID[$g]=0
      fi
    done
  done
  if [ "$stance" = "rs" ]; then name="tgt_r$(printf '%02d' $seed)"; else name="tgt_l$(printf '%02d' $seed)"; fi
  nohup $PY v32/train_target.py --stance $stance --seed $seed --num-envs 2048 \
    --num-steps 16 --num-updates 100 --device cuda:$free_gpu \
    --out-dir v32/targets/$name > v32/targets_${name}.log 2>&1 &
  GPU_PID[$free_gpu]=$!
  echo "[wave] launched $name on cuda:$free_gpu pid $!"
  sleep 5
done
while :; do
  alldone=1
  for g in 0 1 2 3 4 5 6; do
    if [ "${GPU_PID[$g]}" != "0" ]; then
      if kill -0 ${GPU_PID[$g]} 2>/dev/null; then alldone=0; else GPU_PID[$g]=0; fi
    fi
  done
  [ $alldone = "1" ] && break
  sleep 30
done
echo "[wave] ALL DONE"

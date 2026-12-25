#!/bin/bash
# 靶子池全量训练调度器:15 个剩余任务 × 7 GPU(0-6),槽位空出即补
# tgt_r00 已在 cuda:0 手动训练中(本脚本不占其槽位,从下一轮起复用)
H=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
cd $H

declare -A GPU_BUSY
for g in 0 1 2 3 4 5 6; do GPU_BUSY[$g]=0; done
GPU_BUSY[0]=1  # tgt_r00 占用中

jobs=()
for s in 1 2 3 4 5 6 7; do jobs+=("rs $s"); done
for s in 0 1 2 3 4 5 6 7; do jobs+=("ls $s"); done

for job in "${jobs[@]}"; do
  read stance seed <<< "$job"
  # 等一个空槽
  while :; do
    free_gpu=-1
    for g in 0 1 2 3 4 5 6; do
      if [ "${GPU_BUSY[$g]}" = "0" ]; then free_gpu=$g; break; fi
    done
    [ $free_gpu -ge 0 ] && break
    sleep 20
    # 收割已结束的进程
    for pid in $(jobs -p); do kill -0 $pid 2>/dev/null || true; done
    # 简单起见:用 nvidia-smi 判定槽位太粗,改用 wait -n 机制之外的轮询
    # 检查各 GPU 上我们自己启动的进程
    for g in 0 1 2 3 4 5 6; do
      if [ "${GPU_BUSY[$g]}" != "0" ] && [ "${GPU_BUSY[$g]}" != "1" ]; then
        kill -0 ${GPU_BUSY[$g]} 2>/dev/null || GPU_BUSY[$g]=0
      fi
    done
    # GPU0 的 r00 是外部启动的,靠产物文件出现判定完成
    if [ "${GPU_BUSY[0]}" = "1" ] && [ -f "$H/v32/targets/tgt_r00/unit_meta.json" ]; then GPU_BUSY[0]=0; fi
  done
  name="tgt_${stance}$(printf '%02d' $seed)"
  mkdir -p $H/v32/targets
  nohup $PY v32/train_target.py --stance $stance --seed $seed --num-envs 2048 \
    --num-steps 16 --num-updates 100 --device cuda:$free_gpu \
    --out-dir v32/targets/$name > v32/targets_${name}.log 2>&1 &
  GPU_BUSY[$free_gpu]=$!
  echo "[wave] launched $name on cuda:$free_gpu pid $!"
  sleep 5
done
# 等全部收尾
while :; do
  alldone=1
  for g in 0 1 2 3 4 5 6; do
    if [ "${GPU_BUSY[$g]}" != "0" ] && [ "${GPU_BUSY[$g]}" != "1" ]; then
      if kill -0 ${GPU_BUSY[$g]} 2>/dev/null; then alldone=0; else GPU_BUSY[$g]=0; fi
    fi
  done
  [ $alldone = "1" ] && break
  sleep 30
done
echo "[wave] ALL DONE"

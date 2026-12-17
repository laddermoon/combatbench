#!/bin/bash
# render_fleet.sh: 全部注册 tracker × 全部 clip 并行渲染
# 6 条泳道(GPU2-7),tracker round-robin 分派;每 tracker 独立子进程隔离故障
# 用法: bash render_fleet.sh [out_root] [tracker1,tracker2,...](可选,默认全部)
cd "$(dirname "$0")"
OUT=${1:-clipviz_fleet}
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
mkdir -p "$OUT"

if [ $# -ge 2 ]; then
  IFS=',' read -ra NAMES <<< "$2"
else
  NAMES=(gencoord pintracker-s pintracker-l sonic-original sonic-v1-1 sonic-low-latency \
         protomotions scalebfm-m heft humanoid-gpt humanoid-gpt-transformer-216 \
         grit mimic-lite teleopit holomotion holomotion-v1-3-1 holomotion-v1-3-2 \
         holomotion-v1-4-1 holomotion-v1-5-0 holomotion-v2-0-0 \
         mosaic twist2 ufo pmt-rgmt bfm-zero any2track-v2 omnixtreme)
fi

GPUS=(2 3 4 5 6 7)
i=0
for t in "${NAMES[@]}"; do
  gpu=${GPUS[$((i % 6))]}
  lane=$((i % 6))
  echo "[fleet] $t -> gpu$gpu lane$lane"
  # 每条泳道串行:把命令追加到泳道队列文件,由泳道工人依次执行
  echo "$t $gpu" >> "$OUT/lane$lane.queue"
  i=$((i + 1))
done

# 启动 6 个泳道工人
for lane in 0 1 2 3 4 5; do
  (
    while read -r t gpu; do
      [ -z "$t" ] && continue
      echo "[lane$lane] start $t on gpu$gpu"
      MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$gpu timeout 3000 $PY render_all_clips.py \
        --tracker "$t" --out-dir "$OUT/$t" --device cuda:0 \
        > "$OUT/$t.log" 2>&1
      echo "[lane$lane] done $t (exit $?)"
    done < "$OUT/lane$lane.queue"
    echo "[lane$lane] ALL DONE"
  ) > "$OUT/lane$lane.log" 2>&1 &
done
echo "[fleet] 6 lanes launched"

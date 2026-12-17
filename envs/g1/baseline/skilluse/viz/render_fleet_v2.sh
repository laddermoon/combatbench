#!/bin/bash
# render_fleet_v2.sh: 全部 tracker × 全 clip 单机器人参考格式视频(并行)
# 与 v1 区别:用 track_render_clips.py(录制+参考渲染器),输出 clipviz_ref/<tracker>/<clip>.mp4
cd "$(dirname "$0")"
OUT=${1:-clipviz_ref}
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
mkdir -p "$OUT"
rm -f "$OUT"/lane*.queue

if [ $# -ge 2 ]; then
  IFS=',' read -ra NAMES <<< "$2"
else
  NAMES=(supermimic cordev pintracker-s pintracker-l sonic-original sonic-v1-1 sonic-low-latency \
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
  echo "$t $gpu" >> "$OUT/lane$lane.queue"
  i=$((i + 1))
done

for lane in 0 1 2 3 4 5; do
  (
    while read -r t gpu; do
      [ -z "$t" ] && continue
      echo "[lane$lane] start $t on gpu$gpu $(date +%H:%M:%S)"
      MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$gpu timeout 3600 $PY track_render_clips.py \
        --tracker "$t" --out-dir "$OUT/$t" --device cuda:0 \
        > "$OUT/$t.log" 2>&1
      echo "[lane$lane] done $t (exit $?) $(date +%H:%M:%S)"
    done < "$OUT/lane$lane.queue"
    echo "[lane$lane] ALL DONE"
  ) > "$OUT/lane$lane.log" 2>&1 &
done
echo "[fleet] 6 lanes launched"

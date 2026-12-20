#!/bin/bash
# meta-vs-meta 组内循环赛: 5 tracker × {x1组, x2组} 全配对双向对决
# 每组 C(5,2)=10 对 × 双向(A当rb0 / B当rb0) × 10局 = 20 job/组, 40 job 总计
# Worker 分配: 组A → GPU0,1; 组B → GPU2,3 (每 worker 串行消费任务队列)
cd "$(dirname "$0")/.."
HV=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
OUT=runs/mvm_eval
mkdir -p "$OUT"
LOG=$OUT/mvm_tournament.log
echo "[$(date '+%H:%M:%S')] mvm tournament start" >> "$LOG"

# tracker 短名 → {run 前缀, tracker 名}
declare -A TRK=( [sm]=supermimic [sonic]=sonic-original [heft]=heft [pintr]=pintracker-l [holo]=holomotion-v1-5-0 )
declare -A RUN=( [sm]=league_v1_1_sm_mu10 [sonic]=league_v1_1_sonic_mu10 [heft]=league_v1_1_heft_mu10 [pintr]=league_v1_1_pintracker_mu10 [holo]=league_v1_1_holo_mu10 )
ORDER=(sm sonic heft pintr holo)

# 生成任务列表: "gpu_group sfx trkA trkB out.json"
gen_jobs() {
  local sfx=$1 tag=$2   # x1/x2, A/B
  for ((i=0;i<5;i++)); do for ((j=i+1;j<5;j++)); do
    a=${ORDER[$i]}; b=${ORDER[$j]}
    echo "$tag runs/${RUN[$a]}_$sfx runs/${RUN[$b]}_$sfx ${TRK[$a]} ${TRK[$b]} $OUT/${tag}_${a}_vs_${b}.json"
    echo "$tag runs/${RUN[$b]}_$sfx runs/${RUN[$a]}_$sfx ${TRK[$b]} ${TRK[$a]} $OUT/${tag}_${b}_vs_${a}.json"
  done; done
}

run_job() {  # gpu line
  local gpu=$1; shift
  local tag=$1 ra=$2 rb=$3 ta=$4 tb=$5 out=$6
  if [ -f "$out" ]; then echo "[$(date '+%H:%M:%S')] skip $out (exists)" >> "$LOG"; return 0; fi
  echo "[$(date '+%H:%M:%S')] gpu$gpu $tag $(basename $ra) vs $(basename $rb)" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$gpu timeout 1800 $HV meta_vs_meta_eval.py \
    --run-a "$ra" --run-b "$rb" --tracker-a "$ta" --tracker-b "$tb" \
    --device cuda:0 --nenv 10 --macros 300 --out "$out" >> "$LOG" 2>&1
  echo "[$(date '+%H:%M:%S')] gpu$gpu $tag $(basename $ra) vs $(basename $rb) rc=$?" >> "$LOG"
}

# 每组的 job 列表交替喂给 2 个 worker
worker() {  # gpu joblist
  local gpu=$1; shift
  while IFS= read -r line; do [ -n "$line" ] && run_job "$gpu" $line; done
}

JOBS_A=$(mktemp); JOBS_B=$(mktemp)
gen_jobs x1 A > "$JOBS_A"; gen_jobs x2 B > "$JOBS_B"

# 交替分配给各组 2 个 worker
awk 'NR%2==1' "$JOBS_A" | worker 0 & W1=$!
awk 'NR%2==0' "$JOBS_A" | worker 1 & W2=$!
awk 'NR%2==1' "$JOBS_B" | worker 2 & W3=$!
awk 'NR%2==0' "$JOBS_B" | worker 3 & W4=$!
wait $W1 $W2 $W3 $W4
echo "[$(date '+%H:%M:%S')] ALL DONE" >> "$LOG"

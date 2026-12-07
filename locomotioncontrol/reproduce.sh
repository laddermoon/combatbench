#!/usr/bin/env bash
set -euo pipefail
cd /data1/mono/things/combatbench
export PYTHONPATH=/data1/mono/things/combatbench
PY=envs/g1/.venv/bin/python

# 0. External adapter/checkpoint bootstrap (idempotent, sha256-verified).
bash locomotioncontrol/scripts/bootstrap_external.sh

# 1. Admission tracking (10 clips each; parallel GPU assignment can be adjusted).
CUDA_VISIBLE_DEVICES=5 $PY locomotioncontrol/scripts/admission_tracking.py --controller c0 --device cuda:0 --seed 0 --out locomotioncontrol/runs/admission_c0 > locomotioncontrol/runs/admission_c0.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 $PY locomotioncontrol/scripts/admission_tracking.py --controller c1 --device cuda:0 --seed 0 --out locomotioncontrol/runs/admission_c1 > locomotioncontrol/runs/admission_c1.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 $PY locomotioncontrol/scripts/admission_tracking.py --controller cweak --device cuda:0 --seed 0 --out locomotioncontrol/runs/admission_cweak > locomotioncontrol/runs/admission_cweak.log 2>&1 &
wait

# 2. Main round-robin league. The first 20 rounds/pair include self-play
# reference pairs. Rounds 20-59 extend only cross-controller pairs: self-play
# is a symmetry diagnostic and is not resampled by the Bradley-Terry bootstrap.
run_league_batch() {
  local seed="$1" out="$2" offset="$3" extra="$4" log="$5"
  MUJOCO_GL=egl $PY locomotioncontrol/scripts/run_league.py \
    --controllers c0 c1 cweak --rounds 20 --round-offset "$offset" --append \
    --seed "$seed" $extra \
    --devices cuda:0 cuda:1 cuda:2 cuda:4 cuda:5 cuda:7 \
    --out "$out" > "$log" 2>&1
}

# Batch layout is explicit so the report and reproduction use the same 60-round
# design: 20 full rounds + 40 cross-controller extension rounds per pair.
MUJOCO_GL=egl $PY locomotioncontrol/scripts/run_league.py \
  --controllers c0 c1 cweak --rounds 20 --seed 20261207 \
  --devices cuda:0 cuda:1 cuda:2 cuda:4 cuda:5 cuda:7 \
  --out locomotioncontrol/runs/league_main > locomotioncontrol/runs/league_main.log 2>&1
run_league_batch 20261207 locomotioncontrol/runs/league_main 20 --cross-only locomotioncontrol/runs/league_main_e20.log
run_league_batch 20261207 locomotioncontrol/runs/league_main 40 --cross-only locomotioncontrol/runs/league_main_e40.log

# 2b. Independent seed repetition required by A3 ordering-stability check.
MUJOCO_GL=egl $PY locomotioncontrol/scripts/run_league.py \
  --controllers c0 c1 cweak --rounds 20 --seed 31415926 \
  --devices cuda:0 cuda:1 cuda:2 cuda:4 cuda:5 cuda:7 \
  --out locomotioncontrol/runs/league_seed2 > locomotioncontrol/runs/league_seed2.log 2>&1
run_league_batch 31415926 locomotioncontrol/runs/league_seed2 20 --cross-only locomotioncontrol/runs/league_seed2_e20.log
run_league_batch 31415926 locomotioncontrol/runs/league_seed2 40 --cross-only locomotioncontrol/runs/league_seed2_e40.log

# 3. Robustness cards. These are independent and can also be run in parallel.
CUDA_VISIBLE_DEVICES=5 MUJOCO_GL=egl $PY locomotioncontrol/scripts/run_robustness.py --controller c0 --device cuda:0 --out locomotioncontrol/runs/robustness_c0 > locomotioncontrol/runs/robustness_c0.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 MUJOCO_GL=egl $PY locomotioncontrol/scripts/run_robustness.py --controller c1 --device cuda:0 --out locomotioncontrol/runs/robustness_c1 > locomotioncontrol/runs/robustness_c1.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl $PY locomotioncontrol/scripts/run_robustness.py --controller cweak --device cuda:0 --out locomotioncontrol/runs/robustness_cweak > locomotioncontrol/runs/robustness_cweak.log 2>&1 &
wait

# 4. Build comparison panels and assemble report.
$PY locomotioncontrol/scripts/make_video_panels.py || true
$PY locomotioncontrol/scripts/generate_results.py

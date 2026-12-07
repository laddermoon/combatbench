#!/usr/bin/env bash
set -euo pipefail
cd /data1/mono/things/combatbench
export PYTHONPATH=/data1/mono/things/combatbench
run_one() {
  local ctl="$1" gpu="$2"
  CUDA_VISIBLE_DEVICES="$gpu" envs/g1/.venv/bin/python locomotioncontrol/scripts/admission_tracking.py \
    --controller "$ctl" --device cuda:0 --seed 0 \
    --out "locomotioncontrol/runs/admission_${ctl}" \
    > "locomotioncontrol/runs/admission_${ctl}.log" 2>&1
}
run_one c0 4 & p0=$!
run_one c1 6 & p1=$!
run_one cweak 7 & p2=$!
rc=0
wait $p0 || rc=1
wait $p1 || rc=1
wait $p2 || rc=1
exit $rc

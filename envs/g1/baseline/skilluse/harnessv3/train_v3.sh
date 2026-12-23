#!/usr/bin/env bash
set -euo pipefail
SKILL=""; ATK=supermimic; DEF=supermimic; RUN_ROOT=""; GPUS="0,1"; SEED=0; NENVS=1024; SMOKE=0
while [[ $# -gt 0 ]]; do case "$1" in
 --skill) SKILL="$2"; shift 2;; --atk-tracker) ATK="$2"; shift 2;; --def-tracker) DEF="$2"; shift 2;;
 --run-root) RUN_ROOT="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --seed) SEED="$2"; shift 2;;
 --num-envs) NENVS="$2"; shift 2;; --smoke) SMOKE=1; shift;; *) echo "unknown arg $1"; exit 2;; esac; done
[[ -n "$SKILL" && -n "$RUN_ROOT" ]] || { echo "--skill/--run-root required"; exit 2; }
H3=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3
BASE=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite
ATOM=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json
CACHE=/data1/dev/combatbench_v3/cache/dynlib
mkdir -p "$RUN_ROOT"
DYNLIB=$(PYTHONPATH="$H3" /data1/mono/things/combatbench/envs/g1/.venv/bin/python - "$SKILL" "$BASE" "$ATOM" "$CACHE" <<'PY'
import sys
from skill_spec import load_skill_spec
from dynamic_library import build_dynamic_library
print(build_dynamic_library(load_skill_spec(sys.argv[1]),sys.argv[2],sys.argv[3],sys.argv[4]).root)
PY
)
echo "[v3] dynlib=$DYNLIB"
export SKILL_LIB="$DYNLIB" V3_SKILL_SPEC="$SKILL"
SYNC="$RUN_ROOT/sync"; mkdir -p "$SYNC" "$RUN_ROOT/attacker" "$RUN_ROOT/defender"
IFS=',' read -r G0 G1 <<< "$GPUS"; G1=${G1:-$G0}
COMMON=(--sync-dir "$SYNC" --num-envs "$NENVS" --seed "$SEED" --attacker-tracker "$ATK" --defender-tracker "$DEF")
[[ "$SMOKE" == 1 ]] && COMMON+=(--smoke)
CUDA_VISIBLE_DEVICES="$G0" PYTHONPATH="$H3" /data1/mono/things/combatbench/envs/g1/.venv/bin/python "$H3/train_league_specialist.py" --agent-id 0 --run-dir "$RUN_ROOT/attacker" "${COMMON[@]}" >"$RUN_ROOT/attacker.log" 2>&1 & PA=$!
CUDA_VISIBLE_DEVICES="$G1" PYTHONPATH="$H3" /data1/mono/things/combatbench/envs/g1/.venv/bin/python "$H3/train_league_specialist.py" --agent-id 1 --run-dir "$RUN_ROOT/defender" "${COMMON[@]}" >"$RUN_ROOT/defender.log" 2>&1 & PD=$!
echo "$PA" > "$RUN_ROOT/attacker.pid"; echo "$PD" > "$RUN_ROOT/defender.pid"
echo "[v3] launched attacker=$PA defender=$PD logs=$RUN_ROOT/*.log"
wait "$PA"; RA=$?; wait "$PD"; RD=$?
[[ $RA == 0 && $RD == 0 ]] || { echo "[v3] failed attacker=$RA defender=$RD"; exit 1; }
echo "[v3] training complete"

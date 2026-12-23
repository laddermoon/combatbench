#!/usr/bin/env bash
set -euo pipefail

SKILL=""; ATK=supermimic; DEF=supermimic; ATK_CKPT=""; DEF_CKPT=""
RUN_ROOT=""; GPUS="0,1"; SEED=0; NENVS=""; SMOKE=0
GEN_COUNT=16; UPDATES_PER_GEN=50; NSTEPS=16
while [[ $# -gt 0 ]]; do case "$1" in
  --skill) SKILL="$2"; shift 2;;
  --atk-tracker) ATK="$2"; shift 2;;
  --def-tracker) DEF="$2"; shift 2;;
  --atk-checkpoint) ATK_CKPT="$2"; shift 2;;
  --def-checkpoint) DEF_CKPT="$2"; shift 2;;
  --run-root) RUN_ROOT="$2"; shift 2;;
  --gpus) GPUS="$2"; shift 2;;
  --seed) SEED="$2"; shift 2;;
  --num-envs) NENVS="$2"; shift 2;;
  --num-steps) NSTEPS="$2"; shift 2;;
  --gen-count) GEN_COUNT="$2"; shift 2;;
  --updates-per-gen) UPDATES_PER_GEN="$2"; shift 2;;
  --smoke) SMOKE=1; shift;;
  *) echo "unknown arg $1" >&2; exit 2;;
esac; done
[[ -n "$SKILL" && -n "$RUN_ROOT" ]] || { echo "--skill/--run-root required" >&2; exit 2; }
if [[ "$SMOKE" == 1 ]]; then
  GEN_COUNT=3; UPDATES_PER_GEN=2
  [[ -z "$NENVS" ]] && NENVS=64
else
  [[ -z "$NENVS" ]] && NENVS=1024
fi

H3=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3
BASE=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite
ATOM=/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json
CACHE=/data1/dev/combatbench_v3/cache/dynlib
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python
mkdir -p "$RUN_ROOT"

DYNLIB=$(PYTHONPATH="$H3" "$PY" - "$SKILL" "$BASE" "$ATOM" "$CACHE" <<'PYBUILD'
import sys
from skill_spec import load_skill_spec
from dynamic_library import build_dynamic_library
print(build_dynamic_library(load_skill_spec(sys.argv[1]),sys.argv[2],sys.argv[3],sys.argv[4]).root)
PYBUILD
)
echo "[v3] dynlib=$DYNLIB"
export SKILL_LIB="$DYNLIB" V3_SKILL_SPEC="$SKILL"

SYNC="$RUN_ROOT/sync"
mkdir -p "$SYNC" "$RUN_ROOT/attacker" "$RUN_ROOT/defender"
cp "$SKILL" "$RUN_ROOT/skill_spec.yaml"

PYTHONPATH="$H3" "$PY" - "$RUN_ROOT" "$SKILL" "$DYNLIB" "$ATK" "$ATK_CKPT" "$DEF" "$DEF_CKPT" "$SEED" "$NENVS" "$SMOKE" "$GEN_COUNT" "$UPDATES_PER_GEN" "$NSTEPS" <<'PYCFG'
import sys,json,subprocess
from pathlib import Path
from skill_spec import load_skill_spec
from tracker_meta import tracker_meta

run,skillp,dynlib,atk,atk_ck,dfc,def_ck,seed,nenvs,smoke,gens,updates,nsteps=sys.argv[1:]
repo=Path('/data1/mono/things/combatbench')
spec=load_skill_spec(skillp)
v3=json.load(open(Path(dynlib)/'v3_library.json'))
commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
dirty=bool(subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip())
atk_meta=tracker_meta(atk,atk_ck or None)
def_meta=tracker_meta(dfc,def_ck or None)
cfg={
 'schema':'combatbench.v3.config/v1',
 'harness_version':'v3.0',
 'rules_version':'v2.2.2',
 'git_commit':commit,
 'git_dirty':dirty,
 'skill':{'id':spec.skill_id,'hash':spec.skill_hash,'cat':spec.cat,'spec_file':'skill_spec.yaml'},
 'base_library':{
   'movement_defense_hash':v3.get('movement_defense_hash'),
   'category_vocab_hash':v3.get('category_vocab_hash'),
   'base_hash':v3.get('base_hash'),
   'dynlib_hash':v3.get('dynlib_hash') or Path(dynlib).name,
   'attack_clip_id':v3.get('attack_clip_id'),
   'dynlib_path':dynlib,
 },
 'trackers':{'attacker':atk_meta,'defender':def_meta},
 'training':{
   'base_seed':int(seed),'num_envs':int(nenvs),'smoke':smoke=='1',
   'gen_count':int(gens),'updates_per_gen':int(updates),
   'trunc_min':150,'trunc_max':300,
   'ppo':{'gamma':0.995,'lambda':0.97,'num_steps':int(nsteps)},
   'pfsp':{'p':2.0,'eta':0.1,'attack_defender_prob':1.0,'ledger_decay':0.7,'ledger_n0':4.0},
 },
 'seat_role_map':{'0':'attacker','1':'defender'},
}
Path(run,'league_config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
print(f"[v3] league_config.json written atk={atk_meta['name']} def={def_meta['name']}")
PYCFG

IFS=',' read -r G0 G1 <<< "$GPUS"; G1=${G1:-$G0}
COMMON=(--sync-dir "$SYNC" --num-envs "$NENVS" --seed "$SEED"
        --gen-count "$GEN_COUNT" --updates-per-gen "$UPDATES_PER_GEN" --num-steps "$NSTEPS"
        --attacker-tracker "$ATK" --defender-tracker "$DEF")
[[ -n "$ATK_CKPT" ]] && COMMON+=(--attacker-checkpoint "$ATK_CKPT")
[[ -n "$DEF_CKPT" ]] && COMMON+=(--defender-checkpoint "$DEF_CKPT")
[[ "$SMOKE" == 1 ]] && COMMON+=(--smoke)

CUDA_VISIBLE_DEVICES="$G0" PYTHONPATH="$H3" "$PY" "$H3/train_league_specialist.py" \
  --agent-id 0 --run-dir "$RUN_ROOT/attacker" "${COMMON[@]}" >"$RUN_ROOT/attacker.log" 2>&1 & PA=$!
CUDA_VISIBLE_DEVICES="$G1" PYTHONPATH="$H3" "$PY" "$H3/train_league_specialist.py" \
  --agent-id 1 --run-dir "$RUN_ROOT/defender" "${COMMON[@]}" >"$RUN_ROOT/defender.log" 2>&1 & PD=$!
echo "$PA" > "$RUN_ROOT/attacker.pid"; echo "$PD" > "$RUN_ROOT/defender.pid"
echo "[v3] launched attacker=$PA defender=$PD logs=$RUN_ROOT/*.log"

set +e
wait "$PA"; RA=$?
wait "$PD"; RD=$?
set -e
[[ $RA == 0 && $RD == 0 ]] || { echo "[v3] failed attacker=$RA defender=$RD" >&2; exit 1; }
echo "[v3] training complete"

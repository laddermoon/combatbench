"""把 ELITE 攻击 clip 材料化为 combatbench.skill/v1 YAML。"""
from __future__ import annotations

import argparse
from pathlib import Path

from dynamic_library import elite_clip_artifacts
from skill_spec import compute_skill_hash,dump_skill_spec
from strike_parts import load_strike_table

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/frame_library_elite'
ATOM=ROOT/'data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json'

def materialize(clip_name:str,out:str|Path):
    rows=load_strike_table(Path(__file__).with_name('STRIKE_PARTS_ELITE_SEED.md'))
    row=next((r for r in rows.values() if r['clip_name']==clip_name),None)
    if row is None: raise KeyError(f'打击表无 clip: {clip_name}')
    import json
    am=json.load(open(ATOM))['clips'][clip_name]
    typ='punch' if all(g.endswith('_HAND') for g in row['groups']) else 'kick'
    raw={'schema':'combatbench.skill/v1','skill_id':'elite_'+clip_name.removeprefix('accad_'),'display_name':clip_name,
      'source':{'kind':'elite_clip','clip_name':clip_name,'path':None},'motion':{'fps':50,'joint_layout':'g1_elite_v1'},
      'semantics':{'cat':am['subtype'],'attack_type':typ,'atom_window_rel_v2lock':list(am['atom_window_rel_v2lock']),'allowed_strike_groups':list(row['groups'])},
      'provenance':{'source_dataset':'ACCAD','annotation':'atom_annotations.json + STRIKE_PARTS_ELITE_SEED.md','notes':'materialized from ELITE seed corpus'},
      'skill_hash':'0'*64}
    blobs=elite_clip_artifacts(BASE,ATOM,clip_name)
    raw['skill_hash']=compute_skill_hash(raw,blobs)
    return dump_skill_spec(raw,out)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--clip',required=True); ap.add_argument('--out',required=True)
    a=ap.parse_args(); print(materialize(a.clip,a.out))
if __name__=='__main__': main()

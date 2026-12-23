"""V3 pair-level eval stats 聚合(非 cross-matrix)。"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

def rows_from(path):
    d=json.load(open(path))
    for seat,m in d.get('seats',{}).items():
        yield {'stats_file':str(path),'seat':seat,'atk_tracker':d.get('atk_tracker'),'def_tracker':d.get('def_tracker'),'nenv':d.get('nenv'),'macros':d.get('macros'),**{k:m.get(k) for k in ('hit_points_per_min','exec_per_min','hit_rate','miss_rate','knockdowns_per_min','attacker_falls_per_min','knockdown_income_share','d_mean','total_score_with_ko_per_round')}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('inputs',nargs='+'); ap.add_argument('--out',required=True)
    a=ap.parse_args(); rows=[]
    for x in a.inputs:
        p=Path(x)
        files=[p] if p.is_file() else sorted(p.glob('**/eval_stats*.json'))
        for f in files: rows.extend(rows_from(f))
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    keys=sorted({k for r in rows for k in r})
    with open(out,'w',newline='') as f:
        w=csv.DictWriter(f,keys); w.writeheader(); w.writerows(rows)
    with open(out.with_suffix('.json'),'w') as f: json.dump(rows,f,indent=1)
    print(f'[aggregate] rows={len(rows)} csv={out} json={out.with_suffix(".json")}')
if __name__=='__main__': main()

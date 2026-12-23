"""V3 pair-level eval stats 聚合(非 cross-matrix)。

输入 eval JSON 文件或 run root;输出每个 eval 的明细行 + 按 assay/seed 组加权聚合行。
"""
from __future__ import annotations

import argparse,csv,json
from collections import defaultdict
from pathlib import Path

METRIC_KEYS=('zero_sum_income_per_min','hit_points_per_min','knockdowns_per_min','exec_per_min','hit_rate','miss_rate','graze_rate','attacker_falls_per_min','knockdown_income_share')

def _get(d,*ks):
    for k in ks:
        if not isinstance(d,dict): return None
        d=d.get(k)
    return d

def eval_row(path: Path) -> dict:
    d=json.load(open(path))
    if d.get('schema')!='combatbench.v3_eval/v1':
        raise ValueError(f'{path} 不是 combatbench.v3_eval/v1')
    row={
      'kind':'eval','stats_file':str(path),
      'skill_id':_get(d,'skill','id'),'skill_hash':_get(d,'skill','hash'),'skill_cat':_get(d,'skill','cat'),
      'attacker_tracker':_get(d,'attacker_tracker','name'),'attacker_checkpoint_hash':_get(d,'attacker_tracker','checkpoint_hash'),
      'defender_tracker':_get(d,'defender_tracker','name'),'defender_checkpoint_hash':_get(d,'defender_tracker','checkpoint_hash'),
      'rules_version':d.get('rules_version'),'movement_defense_hash':_get(d,'base_library','movement_defense_hash'),
      'category_vocab_hash':_get(d,'base_library','category_vocab_hash'),
      'seed':_get(d,'training','seed'),'nenv':_get(d,'evaluation','nenv'),'macros':_get(d,'evaluation','macros'),
      'sim_minutes':_get(d,'raw','sim_minutes'),
    }
    for k in METRIC_KEYS: row[k]=_get(d,'metrics',k)
    return row

def group_key(r):
    return (r['skill_hash'],r['attacker_tracker'],r['attacker_checkpoint_hash'],r['defender_tracker'],r['defender_checkpoint_hash'],r['rules_version'],r['movement_defense_hash'],r['category_vocab_hash'])

def weighted_group(rows):
    raw=[]
    for r in rows:
        d=json.load(open(r['stats_file']))['raw']; raw.append(d)
    minutes=sum(float(x.get('sim_minutes') or 0) for x in raw)
    hp=sum(float(x.get('hit_points') or 0) for x in raw)
    kd=sum(float(x.get('knockdowns') or 0) for x in raw)
    starts=sum(float(x.get('exec_starts') or 0) for x in raw)
    ends=sum(float(x.get('exec_ends') or 0) for x in raw)
    misses=sum(float(x.get('misses') or 0) for x in raw)
    grazes=sum(float(x.get('graze_ends') or 0) for x in raw)
    falls=sum(float(x.get('attacker_falls') or 0) for x in raw)
    denom=hp+20*kd
    out=dict(rows[0])
    out.update({'kind':'aggregate','stats_file':'','seed':'<multi>','nenv':sum(int(r['nenv'] or 0) for r in rows),'macros':'<multi>','sim_minutes':minutes,
      'zero_sum_income_per_min':denom/minutes if minutes>0 else None,
      'hit_points_per_min':hp/minutes if minutes>0 else None,
      'knockdowns_per_min':kd/minutes if minutes>0 else None,
      'exec_per_min':starts/minutes if minutes>0 else None,
      'hit_rate':(1-misses/ends) if ends>0 else None,
      'miss_rate':misses/ends if ends>0 else None,
      'graze_rate':grazes/ends if ends>0 else None,
      'attacker_falls_per_min':falls/minutes if minutes>0 else None,
      'knockdown_income_share':(20*kd/denom) if denom>0 else None,
      'eval_count':len(rows)})
    return out

def collect(inputs):
    files=[]
    for x in inputs:
        p=Path(x)
        if p.is_file(): files.append(p)
        elif (p/'eval').is_dir(): files.extend(sorted((p/'eval').glob('*.json')))
        else: files.extend(sorted(p.glob('**/eval_stats*.json')))
    return [eval_row(f) for f in files]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('inputs',nargs='+'); ap.add_argument('--out',required=True)
    a=ap.parse_args(); rows=collect(a.inputs)
    groups=defaultdict(list)
    for r in rows: groups[group_key(r)].append(r)
    outrows=rows+[weighted_group(rs) for rs in groups.values()]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    keys=['kind','skill_id','skill_hash','skill_cat','attacker_tracker','attacker_checkpoint_hash','defender_tracker','defender_checkpoint_hash','seed','eval_count','nenv','macros','sim_minutes']+list(METRIC_KEYS)+['rules_version','movement_defense_hash','category_vocab_hash','stats_file']
    with open(out,'w',newline='') as f:
        w=csv.DictWriter(f,keys,extrasaction='ignore'); w.writeheader(); w.writerows(outrows)
    out.with_suffix('.json').write_text(json.dumps(outrows,indent=1,ensure_ascii=False)+'\n')
    print(f'[aggregate] eval_rows={len(rows)} groups={len(groups)} csv={out} json={out.with_suffix(".json")}')
if __name__=='__main__': main()

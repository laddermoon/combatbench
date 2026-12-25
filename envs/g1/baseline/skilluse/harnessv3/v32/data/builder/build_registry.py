"""V32 阶段0:注册表构建(trackers.json / skills.json)。

trackers.json: 18 个被测 tracker——权威来源 TRACKER_FAMILY_BEST_BY_IMPORTANCE.json
(27 个注册条目按 18 个方法/项目家族分组,每家族实测 benchmark 最优者为代表)。
skills.json: 13 个 rs 种子技能,从已构建技能包反读 spec,哈希入档。
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SKILLUSE = HERE.parents[3]
FOCUS = SKILLUSE / 'harnessv3/tracker_focus.json'
FAMILY_BEST = SKILLUSE / 'trackers/TRACKER_FAMILY_BEST_BY_IMPORTANCE.json'
OUT = HERE.parents[0] / 'registry'
SKILLS_DIR = HERE.parents[0] / 'skills'


def main():
    focus = json.load(open(FOCUS))['trackers']
    fams = json.load(open(FAMILY_BEST))['families']
    OUT.mkdir(parents=True, exist_ok=True)

    trackers = {}
    for f in fams:
        rep = f['representative_tracker']
        assert rep in focus, f'tracker_focus 缺 {rep}'
        src = focus[rep]
        trackers[rep] = {
            'name': rep, 'family': f['family_id'],
            'checkpoint': src['checkpoint'], 'checkpoint_sha256': src['checkpoint_sha256'],
            'adapter': src['adapter'],
            'importance_rank': f['rank'], 'importance_score': f['importance_score'],
            'representative_selection': 'TRACKER_FAMILY_BEST_BY_IMPORTANCE.json(实测 benchmark:成功率→joint rmse→body err)',
        }
    assert len(trackers) == 18, f'应为 18 家族代表: got {len(trackers)}'

    doc = {
        'schema': 'combatbench.v32registry/v1',
        'source': str(FAMILY_BEST),
        'notes': '18 被测 tracker,每方法/项目家族实测最优代表各一(2026-12-25 权威评定,R3 就此了结)。'
                 'supermimic 同时为靶子低层与托管 embodiment 固定件。修订本表 = 新指纹,下游按仪器纪律追溯。',
        'baseline_lowlevel': 'supermimic',
        'trackers': trackers,
    }
    (OUT / 'trackers.json').write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    print(f'trackers.json: {len(trackers)} entries(权威家族代表)')

    skills = {}
    for pkg in sorted(SKILLS_DIR.iterdir()):
        spec = yaml.safe_load((pkg / 'skill_spec.yaml').read_text())
        skills[spec['skill_id']] = {
            'skill_id': spec['skill_id'], 'stance': spec['semantics']['stance'],
            'cat': spec['semantics']['cat'], 'attack_type': spec['semantics']['attack_type'],
            'atom_window_rel_v2lock': spec['semantics']['atom_window_rel_v2lock'],
            'allowed_strike_groups': spec['semantics']['allowed_strike_groups'],
            'skill_hash': spec['skill_hash'], 'package': str(pkg),
        }
    assert len(skills) == 13 and all(v['stance'] == 'rs' for v in skills.values())
    sdoc = {
        'schema': 'combatbench.v32registry/v1',
        'notes': '第一期 13 个 rs 种子技能。本表是下游(defender 池/meta 组件)的攻击库存;'
                 'SkillAdapter 训练本身不绑定本表——任意符合 combatbench.skill/v2 的包皆可输入(开放协议)。'
                 '第二期镜像扩展时 ls 技能追加为新条目,rs 条目不变。',
        'skills': skills,
    }
    (OUT / 'skills.json').write_text(json.dumps(sdoc, indent=2, ensure_ascii=False))
    print(f'skills.json: {len(skills)} entries,全部 stance=rs')


if __name__ == '__main__':
    main()

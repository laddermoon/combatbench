"""V32 阶段0:注册表构建(trackers.json / skills.json)。

trackers.json: 18 个被测 tracker(家族代表各一)——多版本家族的代表选择暂定,
provisional 标记入档,待 R3 裁决后修订(修订 = 新哈希,按仪器纪律留痕)。
skills.json: 13 个 rs 种子技能,从已构建技能包反读 spec,哈希入档。
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SKILLUSE = HERE.parents[3]
FOCUS = SKILLUSE / 'harnessv3/tracker_focus.json'
OUT = HERE.parents[0] / 'registry'
SKILLS_DIR = HERE.parents[0] / 'skills'

# 18 个终定清单(PIPELINE_PLAN §1.1)。多版本家族:值为 provisional 代表选择(待 R3)。
REPRESENTATIVES = {
    'any2track-v2': 'any2track-v2', 'bfm-zero': 'bfm-zero', 'cordev': 'cordev', 'grit': 'grit',
    'heft': 'heft', 'holomotion': 'holomotion-v2-0-0', 'humanoid-gpt': 'humanoid-gpt',
    'mimic-lite': 'mimic-lite', 'mosaic': 'mosaic', 'omnixtreme': 'omnixtreme',
    'pintracker': 'pintracker-l', 'pmt-rgmt': 'pmt-rgmt', 'protomotions': 'protomotions',
    'scalebfm-m': 'scalebfm-m', 'sonic': 'sonic-v1-1', 'supermimic': 'supermimic',
    'teleopit': 'teleopit', 'twist2': 'twist2', 'ufo': 'ufo',
}
PROVISIONAL = {'holomotion', 'sonic'}  # pintracker-l 已由设计文档指定,非 provisional
FAMILY_CANDIDATES = {
    'holomotion': ['holomotion', 'holomotion-v1-3-1', 'holomotion-v1-3-2', 'holomotion-v1-4-1', 'holomotion-v1-5-0', 'holomotion-v2-0-0'],
    'sonic': ['sonic-original', 'sonic-v1-1', 'sonic-low-latency'],
    'pintracker': ['pintracker-l', 'pintracker-s'],
}


def main():
    focus = json.load(open(FOCUS))['trackers']
    OUT.mkdir(parents=True, exist_ok=True)

    trackers = {}
    for fam, key in REPRESENTATIVES.items():
        assert key in focus, f'tracker_focus 缺 {key}'
        src = focus[key]
        ent = {
            'name': key, 'family': fam,
            'checkpoint': src['checkpoint'], 'checkpoint_sha256': src['checkpoint_sha256'],
            'adapter': src['adapter'],
        }
        if fam in PROVISIONAL:
            ent['representative_status'] = 'provisional-pending-R3'
            ent['family_candidates'] = FAMILY_CANDIDATES[fam]
        trackers[key] = ent
    assert len(trackers) == 19, f'清单应为 19: got {len(trackers)}'

    doc = {
        'schema': 'combatbench.v32registry/v1',
        'notes': '19 个被测 tracker,家族代表各一(PIPELINE_PLAN §1.1 标题写 18,实际清单 19 名——以清单为准,文档计数待修正)。holomotion/sonic 代表版本为 provisional(待 R3 裁决);'
                 'supermimic 同时为靶子低层与托管 embodiment 固定件。修订本表 = 新指纹,下游按仪器纪律追溯。',
        'baseline_lowlevel': 'supermimic',
        'trackers': trackers,
    }
    (OUT / 'trackers.json').write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    print(f'trackers.json: {len(trackers)} entries')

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

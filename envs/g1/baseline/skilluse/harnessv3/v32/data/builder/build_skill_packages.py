"""V32 阶段0:13 个 rs 攻击技能包材料化(combatbench.skill/v2 自包含格式)。

每个技能包是一个独立目录——spec + clip npz + fragments 自包含,不依赖上游 ELITE 库内部结构。
这是开放协议的身体力行:外部用户造一个同样格式的目录即可输入 SkillAdapter 训练。

v2 相对 v1 的变更:semantics.stance 必填(rs/ls)——站架是技能的一等属性(PIPELINE_PLAN §3.1 断言)。
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SKILLUSE = HERE.parents[3]
UPSTREAM = SKILLUSE / 'data/frame_library_elite'
ATOM_MANIFEST = SKILLUSE / 'data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json'
STRIKE_TABLE = SKILLUSE / 'harnessv3/STRIKE_PARTS_ELITE_SEED.md'
OUT = HERE.parents[0] / 'skills'

# (v32 skill_id, 上游 clip)——13 个右架种子,顺序固定。
SEED_SKILLS = [
    ('rs_roundhouse_leading_right', 'accad_m2ma_kicks_g11_roundhouse_leading_right'),
    ('rs_double_kick',              'accad_m2ma_kicks_g16_double_kick'),
    ('rs_push_kick_right',          'accad_m2ma_kicks_g18_push_kick_right'),
    ('rs_front_kick',               'accad_m2ma_kicks_g3_front_kick'),
    ('rs_sidekick_leading_right',   'accad_m2ma_kicks_g3_sidekick_leading_right'),
    ('rs_back_kick',                'accad_m2ma_kicks_g5_back_kick'),
    ('rs_roundhouse_left',          'accad_m2ma_kicks_g8_roundhouse_left'),
    ('rs_backfist_right',           'accad_m2ma_punches_e12_backfist_right'),
    ('rs_body_jab_right',           'accad_m2ma_punches_e15_body_jab_right'),
    ('rs_jab_right',                'accad_m2ma_punches_e2_jab_right'),
    ('rs_cross_left',               'accad_m2ma_punches_e3_cross_left'),
    ('rs_hook_left',                'accad_m2ma_punches_e5_hook_left'),
    ('rs_hook_right',               'accad_m2ma_punches_e6_hook_right'),
]

GROUP_NAMES = ('L_HAND', 'R_HAND', 'L_FOOT', 'R_FOOT', 'L_SHIN', 'R_SHIN')
ROW_RE = re.compile(r'^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*\[(\d+),(\d+)\]\s*\|[^|]+\|([^|]+)\|')


def canon_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def load_strike_table():
    rows = {}
    for line in open(STRIKE_TABLE):
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        _seat, _cid, clip_name, _cat, _s, _e, parts = m.groups()
        rows[clip_name] = tuple(t.strip() for t in parts.split(',') if t.strip())
    return rows


def canonical_payload(raw: dict) -> dict:
    out = json.loads(json.dumps(raw, ensure_ascii=False))
    out.pop('skill_hash', None)
    if isinstance(out.get('provenance'), dict):
        out['provenance'].pop('notes', None)
    return out


def compute_skill_hash(payload: dict, artifact_blobs: list[bytes]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(canonical_payload(payload), sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode())
    for b in artifact_blobs:
        h.update(len(b).to_bytes(8, 'big'))
        h.update(b)
    return h.hexdigest()


def validate_v2(raw: dict, anchors: list, meta: dict) -> None:
    """combatbench.skill/v2 硬校验(fail loud)——协议文档 SKILL_FORMAT.md 的机器执行版。"""
    assert raw['schema'] == 'combatbench.skill/v2', 'schema 必须是 combatbench.skill/v2'
    for k in ('skill_id', 'display_name', 'source', 'motion', 'semantics', 'provenance', 'skill_hash'):
        assert k in raw, f'缺必填字段: {k}'
    assert raw['source'].get('kind') == 'package', 'v2 只接受自包含 package'
    assert int(raw['motion'].get('fps', 0)) == 50, 'fps 必须 50'
    assert raw['motion'].get('joint_layout') == 'g1_elite_v1', 'joint_layout 必须 g1_elite_v1'
    sem = raw['semantics']
    assert sem.get('stance') in ('rs', 'ls'), f"stance 必须 rs|ls: {sem.get('stance')}"
    cat = sem.get('cat', '')
    assert cat and re.match(r'^[a-z0-9_]+$', cat), f'cat 非法: {cat!r}'
    assert cat not in ('idle', 'advance', 'retreat', 'sidestep', 'turn', 'bounce', 'block', 'dodge', 'getup'), \
        f'cat={cat!r} 与底座词表冲突'
    s, e = sem['atom_window_rel_v2lock']
    assert isinstance(s, int) and isinstance(e, int) and 0 <= s < e, f'atom window 非法: {[s, e]}'
    groups = sem['allowed_strike_groups']
    assert groups and all(g in GROUP_NAMES for g in groups), f'strike groups 非法: {groups}'
    typ = sem['attack_type']
    assert typ in ('kick', 'punch'), 'attack_type 必须 kick|punch'
    if typ == 'punch':
        assert all(g.endswith('_HAND') for g in groups), 'punch 只允许 *_HAND'
    else:
        assert not any(g.endswith('_HAND') for g in groups), 'kick 只允许 *_FOOT/*_SHIN'
    # 锚点一致性
    ts = sorted(int(a['t']) for a in anchors)
    assert ts and all(t % 5 == 0 for t in ts) and all(b - a == 5 for a, b in zip(ts, ts[1:])), '锚点须 stride=5 连续'
    assert {a['cat'] for a in anchors} == {cat}, '锚点 cat 与 semantics.cat 不一致'
    n_anchor = int(meta['n_anchor'])
    assert len(anchors) == n_anchor, '锚点数与 meta 不符'
    f_last = 5 * (n_anchor - 1)
    assert e <= f_last, f'atom e={e} 超出末锚点 {f_last}'
    assert any(int(a['t']) <= s for a in anchors), 'atom entry 锚点不存在'
    assert re.fullmatch(r'[0-9a-f]{64}', raw['skill_hash']), 'skill_hash 必须 sha256 hex'


def main():
    strikes = load_strike_table()
    am = json.load(open(ATOM_MANIFEST))['clips']
    cm0 = json.load(open(UPSTREAM / 'clips_meta.json'))
    ai0 = json.load(open(UPSTREAM / 'anchor_info.json'))
    old_idx = {m['name']: i for i, m in enumerate(cm0)}

    built = []
    for skill_id, clip in SEED_SKILLS:
        assert clip in am, f'atom manifest 缺 {clip}'
        assert clip in strikes, f'打击表缺 {clip}'
        oi = old_idx[clip]
        meta0 = next(m for m in cm0 if m['name'] == clip)
        anchors_local = sorted([{'t': int(a['t']), 'cat': a['cat']} for a in ai0['anchors'] if a['clip'] == oi],
                               key=lambda a: a['t'])
        entry = am[clip]
        groups = list(strikes[clip])
        typ = 'punch' if all(g.endswith('_HAND') for g in groups) else 'kick'
        window = list(entry['atom_window_rel_v2lock'])
        cat = entry['subtype']

        meta_frag = {
            'name': clip, 'nframes': int(meta0['nframes']), 'n_anchor': int(meta0['n_anchor']),
            'cat': cat, 'atom_window_rel_v2lock': window, 'anchor_roles_v2': entry['anchor_roles_v2'],
        }
        pkg = OUT / skill_id
        pkg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(UPSTREAM / 'padded_clips' / (clip + '.npz'), pkg / (clip + '.npz'))
        (pkg / 'clips_meta.fragment.json').write_text(json.dumps(meta_frag, indent=2, ensure_ascii=False))
        (pkg / 'anchor_info.fragment.json').write_text(json.dumps(anchors_local, indent=2))

        raw = {
            'schema': 'combatbench.skill/v2',
            'skill_id': skill_id,
            'display_name': f'{skill_id}(ELITE 种子,右架)',
            'source': {'kind': 'package', 'clip_name': clip},
            'motion': {'fps': 50, 'joint_layout': 'g1_elite_v1'},
            'semantics': {
                'cat': cat, 'attack_type': typ, 'stance': 'rs',
                'atom_window_rel_v2lock': window, 'allowed_strike_groups': groups,
            },
            'provenance': {
                'source_dataset': 'ACCAD/ELITE frame_library_elite',
                'upstream_clip': clip,
                'annotation': 'atom_annotations.json + STRIKE_PARTS_ELITE_SEED.md',
            },
            'skill_hash': '0' * 64,
        }
        blobs = [
            (pkg / (clip + '.npz')).read_bytes(),
            canon_bytes(meta_frag),
            canon_bytes(anchors_local),
        ]
        raw['skill_hash'] = compute_skill_hash(raw, blobs)
        validate_v2(raw, anchors_local, meta_frag)
        (pkg / 'skill_spec.yaml').write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
        built.append({'skill_id': skill_id, 'clip': clip, 'cat': cat, 'type': typ,
                      'window': window, 'n_anchor': int(meta0['n_anchor']), 'hash': raw['skill_hash'][:12]})
        print(f"  {skill_id:32s} cat={cat:12s} win={window} anchors={meta0['n_anchor']} hash={raw['skill_hash'][:12]}")

    print(f'\n13 技能包构建完成,输出: {OUT}')


if __name__ == '__main__':
    main()

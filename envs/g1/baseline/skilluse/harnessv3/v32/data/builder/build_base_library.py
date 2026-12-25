"""V32 阶段0:底座库构建(双架一次建全)。

输入: 上游 frame_library_elite(29 clips 中的 14 个非攻击 clip,getup 剔除)。
输出: v32/data/base_library/ —— 28 clips(14 rs 原稿 + 14 ls 严格镜像)+ canonical 锚点地图 + 内容哈希。

canonical 纪律(PIPELINE_PLAN §2.2/§3.1):
- 锚点编号一次覆盖双架全量,自第一天起永不变;
- rs 块 clip 0-13(移动 8 + 防守 6),ls 块 clip 14-28 同序镜像;
- 本库是框架公共剪辑资源:各单元(靶子/defender/adapter)从中取子集构成自己的
  剪辑表,adapter 另加自己的攻击 clip——不存在跨单元统一动作空间(§3.1 锚点调度范式)。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mirror_core import mirror_clip_arrays, fk_check  # noqa: E402

SKILLUSE = HERE.parents[3]  # envs/g1/baseline/skilluse
UPSTREAM = SKILLUSE / 'data/frame_library_elite'
OUT = HERE.parents[0] / 'base_library'
G1_XML = '/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'

FK_TOL_M = 1e-5

# canonical 表:(v32 名, 上游名, 预期 cat)——顺序即 canonical 顺序,永不重排。
# 顺序沿用 SKILL_LIB_ELITE 台账表序(移动 8 后接防守 6)。
RS_CLIPS = [
    ('rs_idle_stand',         'accad_m2ma_stances_d1_stand_to_ready', 'idle'),
    ('rs_step_right',         'accad_mawt_e10_side_step_right',       'sidestep'),
    ('rs_turn_right',         'accad_mawt_e1_turn_around_right',      'turn'),
    ('rs_turn_left',          'accad_mawt_e2_turn_around_left',       'turn'),
    ('rs_advance',            'accad_mawt_e4_quick_advance',          'advance'),
    ('rs_retreat',            'accad_mawt_e6_quick_retreat',          'retreat'),
    ('rs_bounce',             'accad_mawt_e8_bounce',                 'bounce'),
    ('rs_step_left',          'accad_mawt_e9_side_step_left',         'sidestep'),
    ('rs_block_left_high',    'accad_mawt_e11_block_left_high',       'block'),
    ('rs_block_right_high',   'accad_mawt_e13_block_right_high',      'block'),
    ('rs_block_left_middle',  'accad_mawt_e15_block_left_middle',     'block'),
    ('rs_block_right_middle', 'accad_mawt_e16_block_right_middle',    'block'),
    ('rs_dodge_left',         'accad_mawt_e19_dodge_left_t2',         'dodge'),
    ('rs_dodge_right',        'accad_mawt_e20_dodge_right',           'dodge'),
]

MOVEMENT_CATS = ('idle', 'advance', 'retreat', 'sidestep', 'turn', 'bounce')
DEFENSE_CATS = ('block', 'dodge')


def mirror_name(rs_name: str) -> str:
    """rs_x_left_y -> ls_x_right_y:机械 L↔R 互换 + 架前缀替换。"""
    body = rs_name.removeprefix('rs_')
    body = body.replace('_left', '_\x00').replace('_right', '_left').replace('_\x00', '_right')
    return 'ls_' + body


def canon_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def main():
    cm0 = json.load(open(UPSTREAM / 'clips_meta.json'))
    ai0 = json.load(open(UPSTREAM / 'anchor_info.json'))
    old_meta = {m['name']: m for m in cm0}
    old_idx = {m['name']: i for i, m in enumerate(cm0)}

    # ---- 1. 装载 + 校验上游 rs 原稿 ----
    entries = []  # dict(v32name, upstream, cat, nframes, n_anchor, anchors_local, npz_path, mirrored)
    for v32name, up, expect_cat in RS_CLIPS:
        meta = old_meta.get(up)
        assert meta is not None, f'上游缺 clip: {up}'
        oi = old_idx[up]
        anchors = sorted([a for a in ai0['anchors'] if a['clip'] == oi], key=lambda a: a['t'])
        cats = {a['cat'] for a in anchors}
        assert cats == {expect_cat}, f'{up} cat {cats} != {expect_cat}'
        assert len(anchors) == int(meta['n_anchor']), f'{up} 锚点数不符'
        ts = [int(a['t']) for a in anchors]
        assert all(t % 5 == 0 for t in ts) and all(b - a == 5 for a, b in zip(ts, ts[1:])), f'{up} 锚点 stride 异常'
        entries.append(dict(v32name=v32name, upstream=up, cat=expect_cat,
                            nframes=int(meta['nframes']), n_anchor=int(meta['n_anchor']),
                            anchors=anchors, mirrored=False, mirror_of=None))

    # ---- 2. 镜像(FK 验证)----
    OUT_CLIPS = OUT / 'padded_clips'
    OUT_CLIPS.mkdir(parents=True, exist_ok=True)
    ls_entries = []
    for e in entries:
        src = UPSTREAM / 'padded_clips' / (e['upstream'] + '.npz')
        d = np.load(src, allow_pickle=True)
        out, _, _ = mirror_clip_arrays(d)
        lsname = mirror_name(e['v32name'])
        meta = json.loads(str(d['clip_meta_json']))
        meta.update({'v32_clip': lsname, 'stance': 'ls', 'mirrored': True, 'mirror_of': e['v32name'],
                     'upstream_clip': e['upstream']})
        out['clip_meta_json'] = json.dumps(meta, ensure_ascii=False)
        dst = OUT_CLIPS / (lsname + '.npz')
        np.savez(dst, **out)
        err = fk_check(dst, G1_XML)
        assert err is not None and err <= FK_TOL_M, f'{lsname} FK 误差 {err} 超阈'
        assert int(out['joint_pos'].shape[0]) == e['nframes'], '镜像必须逐帧等长'
        ls_entries.append(dict(v32name=lsname, upstream=e['upstream'], cat=e['cat'],
                               nframes=e['nframes'], n_anchor=e['n_anchor'],
                               anchors=e['anchors'], mirrored=True, mirror_of=e['v32name']))
        print(f'  mirror {e["v32name"]} -> {lsname}  FK err {err:.2e}')

    # rs 原稿 FK  sanity + 拷贝(重写 clip_meta_json 加 v32 标注)
    for e in entries:
        src = UPSTREAM / 'padded_clips' / (e['upstream'] + '.npz')
        d = np.load(src, allow_pickle=True)
        outd = {k: d[k] for k in d.files}
        meta = json.loads(str(d['clip_meta_json']))
        meta.update({'v32_clip': e['v32name'], 'stance': 'rs', 'mirrored': False,
                     'upstream_clip': e['upstream']})
        outd['clip_meta_json'] = json.dumps(meta, ensure_ascii=False)
        dst = OUT_CLIPS / (e['v32name'] + '.npz')
        np.savez(dst, **outd)
        err = fk_check(dst, G1_XML)
        assert err is not None and err <= FK_TOL_M, f'{e["v32name"]} 原稿 FK 误差 {err} 超阈(上游数据异常!)'
    print(f'  rs 原稿 14 clips FK 全部 ≤ {FK_TOL_M}')

    # ---- 3. canonical 锚点编号:rs 块(0-13)然后 ls 块(14-27)同序 ----
    all_clips = entries + ls_entries
    newcm, newanchors, owners, cont = [], [], [], []
    foff = 0
    clips_map = []
    for newcid, e in enumerate(all_clips):
        start_anchor = len(newanchors)
        for j, a in enumerate(e['anchors']):
            newanchors.append({'fid': foff + int(a['t']), 'clip': newcid, 't': int(a['t']), 'cat': e['cat']})
            cont.append(start_anchor + j + 1 if j < len(e['anchors']) - 1 else -1)
        for t in range(e['nframes']):
            owners.append({'clip_idx': newcid, 't': t, 'cat': e['cat']})
        foff += e['nframes']
        newcm.append({'name': e['v32name'], 'upstream_clip': e['upstream'], 'stance': 'ls' if e['mirrored'] else 'rs',
                      'cat': e['cat'], 'subtype': old_meta[e['upstream']].get('subtype', e['cat']),
                      'nframes': e['nframes'], 'n_anchor': e['n_anchor'],
                      'mirrored': e['mirrored'], 'mirror_of': e['mirror_of']})
        clips_map.append({'clip_id': newcid, 'name': e['v32name'], 'stance': 'ls' if e['mirrored'] else 'rs',
                          'cat': e['cat'], 'anchor_range': [start_anchor, start_anchor + e['n_anchor'] - 1],
                          'n_anchor': e['n_anchor']})

    n_base = len(newanchors)
    rs_end = sum(e['n_anchor'] for e in entries)
    assert n_base == 2 * rs_end, 'ls 块锚点数必须与 rs 块一致(逐帧等长)'

    json.dump({'schema_version': 1, 'fps': 50, 'quaternion_order': 'wxyz',
               'clips': [{'file': m['name'] + '.npz', 'frames': m['nframes']} for m in newcm]},
              open(OUT_CLIPS / 'manifest.json', 'w'), indent=2)
    json.dump(newcm, open(OUT / 'clips_meta.json', 'w'), indent=2, ensure_ascii=False)
    json.dump({'stride': 5, 'anchors': newanchors, 'continuation': cont}, open(OUT / 'anchor_info.json', 'w'), indent=2)
    json.dump(owners, open(OUT / 'frame_owners.json', 'w'), indent=2)

    # ---- 3.5 atom_manifest.json:harness 装载硬性要求库 clip 与 manifest 一致。
    # 窗口是时间区间,镜像原样继承(PIPELINE_PLAN §1.2);rs/ls 同一份 entry。
    am0 = json.load(open(SKILLUSE / 'data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json'))['clips']
    manclips = {}
    for e in all_clips:
        ent = dict(am0[e['upstream']])
        manclips[e['v32name']] = ent
    json.dump({'schema': 'atom_segments_v32base_v1', 'fps': 50, 'clips': manclips},
              open(OUT / 'atom_manifest.json', 'w'), indent=2, ensure_ascii=False)

    # ---- 3.6 v3_library.json:harness 兼容 shim——无 v3_library.json 时 harness
    # 回退默认 elite manifest 导致校验必崩。attack_clip_id=n_clips 越界占位
    # (legacy dynlib_def 同款技巧):攻击过滤器匹配不到任何 clip,底座永无原子锁定。
    json.dump({'schema': 'v32base-harness-shim/v1', 'attack_clip_id': len(newcm),
               'n_clips': len(newcm), 'n_anchors': n_base,
               'note': 'attack_clip_id 越界=无攻击 clip,harness 兼容 shim,非 dynlib 产物'},
              open(OUT / 'v3_library.json', 'w'), indent=2)

    # ---- 4. canonical_map.json:设计 artifact ----
    def block_range(stance, cats):
        ids = [c for c in clips_map if c['stance'] == stance and c['cat'] in cats]
        return [min(c['anchor_range'][0] for c in ids), max(c['anchor_range'][1] for c in ids)]

    canonical = {
        'schema': 'combatbench.v32base/v2',
        'fps': 50, 'anchor_stride': 5,
        'layout': {
            'base_begin': 0, 'base_end': n_base - 1, 'base_width': n_base,
        },
        'blocks': {
            'rs_movement': block_range('rs', MOVEMENT_CATS), 'rs_defense': block_range('rs', DEFENSE_CATS),
            'ls_movement': block_range('ls', MOVEMENT_CATS), 'ls_defense': block_range('ls', DEFENSE_CATS),
        },
        'cat_vocab': {'movement': list(MOVEMENT_CATS), 'defense': list(DEFENSE_CATS)},
        'clips': clips_map,
        'unit_clip_list_rules': {
            'target': 'movement+defense of own stance(单架,分架独立)',
            'skill_adapter': 'movement of skill stance + 自己的攻击 clip(无防守,永不双架)',
            'defender': 'movement+defense of BOTH stances(双架通用,R12)',
        },
    }
    json.dump(canonical, open(OUT / 'canonical_map.json', 'w'), indent=2, ensure_ascii=False)

    # ---- 5. 内容哈希 ----
    h = hashlib.sha256()
    for m in newcm:
        h.update(canon_bytes(m['name']))
        h.update((OUT_CLIPS / (m['name'] + '.npz')).read_bytes())
        h.update(canon_bytes(m))
    h.update(canon_bytes(newanchors))
    libinfo = {
        'schema': 'combatbench.v32base/v2', 'n_clips': len(newcm), 'n_anchors': n_base,
        'base_library_sha256': h.hexdigest(),
        'upstream': {'frame_library_elite': str(UPSTREAM), 'note': '14 movement/defense clips, getup excluded, attacks excluded'},
    }
    json.dump(libinfo, open(OUT / 'v32_base_library.json', 'w'), indent=2, ensure_ascii=False)
    print(f'\n底座库构建完成: {len(newcm)} clips, {n_base} anchors')
    print(f'hash: {h.hexdigest()[:16]}...  输出: {OUT}')


if __name__ == '__main__':
    main()

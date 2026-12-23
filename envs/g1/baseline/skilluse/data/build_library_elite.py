#!/usr/bin/env python3
"""ELITE 精英库(29 clips 子集)→ harness 锚点库格式转换。

与 build_library_v2 同语义,仅收 SKILL_LIB_ELITE.md 中列出的 clip。
原docstring保留参考:
 v2 动作库 → harness 锚点库格式转换。

输入:  ../data/atom_skill/pipeline/out/{npz,MANIFEST.json}
输出:  ../data/frame_library_v2/
         padded_clips/{manifest.json, *.npz}   — MotionLibrary 消费
         anchor_info.json                      — {stride,anchors,continuation}
         anchor_frames.npy / frame_owners.json / clips_meta.json

语义(与 v1 完全一致,已验证):
  cat = v1 subtype(stance→idle 特例);getup 两条新增 cat='getup'
  锚点 t = k*5 (k<n_anchor);continuation = +5帧锚点或-1(末锚点)
  fid = manifest 顺序拼接的全局帧偏移
"""
import json, shutil
from pathlib import Path
import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z

PIPE = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/pipeline/out')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite')
ELITE_MD = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/SKILL_LIB_ELITE.md')
V1META = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf/clips_meta.json')
STRIDE = 5

def main():
    pipe = json.load(open(PIPE / 'MANIFEST.json'))
    v1meta = json.load(open(V1META))
    v1entries = list(v1meta.values()) if isinstance(v1meta, dict) else v1meta
    subtype_of = {m['name']: m['subtype'] for m in v1entries}
    for g in ('getup_prone_cmu_140_01', 'getup_supine_cmu_140_08'):
        subtype_of[g] = 'getup'

    md = ELITE_MD.read_text()
    names = sorted(n for n in pipe if n in md)
    dropped = sorted(n for n in pipe if n not in md)
    print(f'ELITE: keep {len(names)}, drop {len(dropped)}: {dropped}')
    assert len(names) == 29, f'expect 29 elite clips, got {len(names)}'
    pdir = OUT / 'padded_clips'
    pdir.mkdir(parents=True, exist_ok=True)

    man_clips, clips_meta = [], []
    for name in names:
        src = PIPE / 'npz' / f'{name}.npz'
        nf = int(_load_npz_validated(src)['joint_pos'].shape[0])
        dst = pdir / f'{name}.npz'
        # harness MotionLibrary 必需 quaternion_order 字段(源数据无,补 wxyz)
        import numpy as _np
        _d = _load_npz_validated(src, allow_pickle=True)
        _out = {k: _d[k] for k in _d.keys()}
        if 'quaternion_order' not in _out:
            _out['quaternion_order'] = _np.array('wxyz')
        _np.savez(dst, **_out)
        man_clips.append({'file': f'{name}.npz', 'frames': nf})
        assert nf == pipe[name]['T_total'], f'{name}: npz帧数{nf} != T{pipe[name]["T_total"]}'
        clips_meta.append({
            'name': name, 'subtype': subtype_of[name],
            'nframes': nf, 'n_anchor': pipe[name]['n_anchor'],
            'L_annotated': pipe[name]['L_annotated'],
            'atom_window': pipe[name]['atom_window'],
        })
    json.dump({'schema_version': 1, 'fps': 50, 'quaternion_order': 'wxyz', 'clips': man_clips},
              open(pdir / 'manifest.json', 'w'), indent=1)

    offsets, acc = {}, 0
    for c in man_clips:
        offsets[c['file'].replace('.npz', '')] = acc
        acc += c['frames']
    clip_order = {m['name']: i for i, m in enumerate(clips_meta)}
    anchors = []
    frame_owners = [None] * acc
    for m in clips_meta:
        name, ci = m['name'], clip_order[m['name']]
        cat = 'idle' if m['subtype'] == 'stance' else m['subtype']
        for k in range(m['n_anchor']):
            t = k * STRIDE
            anchors.append({'fid': offsets[name] + t, 'clip': ci, 't': t, 'cat': cat})
        for t in range(m['nframes']):
            frame_owners[offsets[name] + t] = {'clip_idx': ci, 't': t, 'cat': cat}
    aset = {(a['clip'], a['t']): i for i, a in enumerate(anchors)}
    cont = [aset.get((a['clip'], a['t'] + STRIDE), -1) for a in anchors]

    import numpy as np
    np.save(OUT / 'anchor_frames.npy', np.array([a['fid'] for a in anchors], dtype=np.int64))
    json.dump({'stride': STRIDE, 'anchors': anchors, 'continuation': cont},
              open(OUT / 'anchor_info.json', 'w'))
    json.dump(frame_owners, open(OUT / 'frame_owners.json', 'w'))
    json.dump(clips_meta, open(OUT / 'clips_meta.json', 'w'), indent=1)

    cats = sorted(set(a['cat'] for a in anchors))
    print(f'anchors: {len(anchors)}  clips: {len(clips_meta)}  cats({len(cats)}): {cats}')
    print(f'continuation 覆盖: {sum(1 for c in cont if c >= 0)}/{len(cont)}')
    print(f'总帧数: {acc}')

if __name__ == '__main__':
    main()

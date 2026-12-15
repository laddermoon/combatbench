"""AMASS 右前架库锚点表: padded_clips manifest + anchor_info.json + anchor_frames.npy。
无成本矩阵/先验(训练路径不用)。cat = subtype;stand_to_ready 特例命名 'idle'(reset 锚点)。"""
import json
import shutil
from pathlib import Path

import numpy as np

LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf')
STRIDE = 5


def main():
    meta = json.load(open(LIB / 'clips_meta.json'))
    # padded_clips: clips 已物理 padding,直接复制 + manifest
    pdir = LIB / 'padded_clips'
    pdir.mkdir(exist_ok=True)
    clips_sorted = sorted(meta, key=lambda m: m['name'])
    man_clips = []
    for m in clips_sorted:
        dst = pdir / f"{m['name']}.npz"
        if not dst.exists():
            shutil.copy(LIB / 'clips' / f"{m['name']}.npz", dst)
        man_clips.append({'file': f"{m['name']}.npz", 'frames': m['nframes']})
    json.dump({'schema_version': 1, 'fps': 50, 'quaternion_order': 'wxyz', 'clips': man_clips},
              open(pdir / 'manifest.json', 'w'), indent=1)

    # 帧偏移(manifest 顺序拼接)
    offsets, acc = {}, 0
    for c in man_clips:
        offsets[c['file'].replace('.npz', '')] = acc
        acc += c['frames']

    clip_order = {m['name']: i for i, m in enumerate(clips_sorted)}
    anchors = []
    frame_owners = [None] * acc
    for m in clips_sorted:
        name = m['name']
        ci = clip_order[name]
        cat = 'idle' if m['subtype'] == 'stance' else m['subtype']
        for k in range(m['n_anchor']):
            t = k * STRIDE
            anchors.append({'fid': offsets[name] + t, 'clip': ci, 't': t, 'cat': cat})
        for t in range(m['nframes']):
            frame_owners[offsets[name] + t] = {'clip_idx': ci, 't': t, 'cat': cat}

    aset = {(a['clip'], a['t']): i for i, a in enumerate(anchors)}
    cont = [aset.get((a['clip'], a['t'] + STRIDE), -1) for a in anchors]

    np.save(LIB / 'anchor_frames.npy', np.array([a['fid'] for a in anchors], dtype=np.int64))
    json.dump({'stride': STRIDE, 'anchors': anchors, 'continuation': cont},
              open(LIB / 'anchor_info.json', 'w'))
    json.dump(frame_owners, open(LIB / 'frame_owners.json', 'w'))
    cats = sorted(set(a['cat'] for a in anchors))
    print(f'anchors: {len(anchors)}  clips: {len(clips_sorted)}  cats({len(cats)}): {cats}')
    print(f'idle 锚点数: {sum(1 for a in anchors if a["cat"]=="idle")}')
    ncont = sum(1 for c in cont if c >= 0)
    print(f'continuation 覆盖: {ncont}/{len(cont)}')


if __name__ == '__main__':
    main()

"""v4 锚点表: clips 按 manifest 字母序, 锚点 t ∈ {0,5,...}, 每 clip n_anchor 个。"""
import json
from pathlib import Path
import numpy as np

V4 = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v4')
STRIDE = 5

meta = json.load(open(V4 / 'clips_meta.json'))
man = json.load(open(V4 / 'padded_clips/manifest.json'))
man_names = [c['file'].replace('.npz', '') for c in man['clips']]
clip_order = {name: i for i, name in enumerate(man_names)}

# 帧偏移(按 manifest 顺序拼接)
offsets = {}
acc = 0
for c in man['clips']:
    name = c['file'].replace('.npz', '')
    offsets[name] = acc
    acc += c['frames']

anchors = []
frame_owners = [None] * acc
for m in sorted(meta, key=lambda x: clip_order[x['name']]):
    name = m['name']
    ci = clip_order[name]
    na = m['n_anchor']
    base = name.split('_seg')[0]  # 伪类别: 源视频名(含 mirror 标记)
    for k in range(na):
        t = k * STRIDE
        fid = offsets[name] + t
        anchors.append({'fid': fid, 'clip': ci, 't': t, 'cat': base})
    # frame_owners: 全部帧(含 padding)
    nf = m['nframes']
    for t in range(nf):
        frame_owners[offsets[name] + t] = {'clip_idx': ci, 't': t, 'cat': base}

# continuation: (c,t) -> (c,t+5)
aset = {(a['clip'], a['t']): i for i, a in enumerate(anchors)}
cont = [aset.get((a['clip'], a['t'] + STRIDE), -1) for a in anchors]

np.save(V4 / 'anchor_frames.npy', np.array([a['fid'] for a in anchors], dtype=np.int64))
json.dump({'stride': STRIDE,
           'anchors': anchors,
           'continuation': cont}, open(V4 / 'anchor_info.json', 'w'))
json.dump(frame_owners, open(V4 / 'frame_owners.json', 'w'))
# entry_frames: 所有非 padding 帧(兼容旧接口)
entry = []
for m in meta:
    name = m['name']
    for t in range(m['nframes'] - 9):
        entry.append(offsets[name] + t)
np.save(V4 / 'entry_frames.npy', np.array(sorted(entry), dtype=np.int64))

print('anchors:', len(anchors), '(预算 1024)')
print('continuation coverage:', sum(1 for x in cont if x >= 0), '/', len(cont))
print('clips:', len(man_names), ' frames total:', acc)

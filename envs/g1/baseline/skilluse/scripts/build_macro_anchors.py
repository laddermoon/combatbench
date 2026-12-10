"""构建 macro 锚点表:每 clip 内 t ∈ {0,5,10,...} ∩ 合法区。

产出:
- anchor_frames.npy: 锚点 flat fid 数组(索引=macro 动作 id)
- anchor_info.json: 每锚点的 (clip, t, cat) + continuation 表
"""
import json
from pathlib import Path
import numpy as np

LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')
STRIDE = 5

owners = json.load(open(LIB / 'frame_owners.json'))
entry_fids = np.load(LIB / 'entry_frames.npy')

# 每 clip 的合法 entry 帧集合
clip_entries = {}
for f in entry_fids:
    o = owners[int(f)]
    clip_entries.setdefault(o['clip_idx'], {})[o['t']] = int(f)

anchors = []  # (fid, clip, t, cat)
for c in sorted(clip_entries):
    ts = sorted(clip_entries[c])
    tmax = max(ts)
    for t in ts:
        if t % STRIDE == 0:
            f = clip_entries[c][t]
            anchors.append((f, c, t, owners[f]['cat']))

# continuation: 锚点 (c,t) -> (c,t+5) 若后者也是锚点
anchor_set = {(c, t): i for i, (_, c, t, _) in enumerate(anchors)}
cont = []
for i, (_, c, t, _) in enumerate(anchors):
    cont.append(anchor_set.get((c, t + STRIDE), -1))

fids = np.array([a[0] for a in anchors], dtype=np.int64)
np.save(LIB / 'anchor_frames.npy', fids)
json.dump({
    'stride': STRIDE,
    'anchors': [{'fid': int(f), 'clip': c, 't': t, 'cat': cat} for f, c, t, cat in anchors],
    'continuation': cont,
}, open(LIB / 'anchor_info.json', 'w'))
cats = {}
for a in anchors:
    cats[a[3]] = cats.get(a[3], 0) + 1
print(f'anchors: {len(anchors)} (stride {STRIDE})')
print('per-cat:', dict(sorted(cats.items())))
print('continuation coverage:', sum(1 for x in cont if x >= 0), '/', len(cont))

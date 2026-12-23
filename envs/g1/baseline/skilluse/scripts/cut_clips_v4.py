"""按 DATA_PROCESSING_PLAN.md 切 v4 clips: 19 标注段 + 镜像 → frame_library_v4/clips/"""
import json
import math
import shutil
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

SRC = Path('/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v4')
FPS = 50.0
BUFFER = 'kangning-044.mp4'
BUFFER_ANCHORS = 70  # 预算打满 512 非镜像锚点

FRAME_KEYS = ['joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w']


def main():
    data = json.load(open('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/annotations.json'))
    (OUT / 'clips').mkdir(parents=True, exist_ok=True)
    meta = []
    total_anchor = 0
    for fname, segs in sorted(data.items()):
        base = fname.replace('.mp4', '')
        for si, s in enumerate(segs):
            dur = s['end'] - s['start']
            if fname == BUFFER:
                na = BUFFER_ANCHORS  # 缓冲 clip: 砍尾, start 对齐
            else:
                na = math.ceil(dur / 0.1 - 1e-9)
            nf = na * 5 + 9
            f0 = round(s['start'] * FPS)
            for mirror in (False, True):
                srcname = base + ('_mirror' if mirror else '')
                d = _load_npz_validated(SRC / f'{srcname}.npz')
                total = d['joint_pos'].shape[0]
                assert f0 + nf <= total, f'{srcname}: f0={f0}+nf={nf} > total={total}'
                out = {k: d[k][f0:f0 + nf] for k in FRAME_KEYS if k in d}
                out['fps'] = d['fps']
                out['joint_names'] = d['joint_names']
                cname = f'{srcname}_seg{si}'
                np.savez(OUT / 'clips' / f'{cname}.npz', **out)
                meta.append({'name': cname, 'src': srcname, 'f0': f0, 'nframes': nf,
                             'n_anchor': na, 'mirror': mirror})
                if not mirror:
                    total_anchor += na
    json.dump(meta, open(OUT / 'clips_meta.json', 'w'), indent=1)
    print('clips written:', len(meta), ' 非镜像锚点合计:', total_anchor, '(预算 512)')
    print('含镜像总锚点:', total_anchor * 2, '(预算 1024)')


if __name__ == '__main__':
    main()

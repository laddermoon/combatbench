"""按 amass_clips_right_front_v1.yaml 切单面右前架 AMASS clips → frame_library_amass_rf/clips/
独立新库,不覆盖 frame_library_v4。无镜像。锚点 stride=5帧(0.1s)@50fps。
切割规则(用户指定):
  - 尾锚点后必须有 >=4 帧真实数据 —— AMASS 尾部多为抱架静止段,自然满足
  - 数据要求尾锚点后有 13 帧: 不足部分用尾帧复制 padding(nf = na*5+9, 与 v4 同形)
"""
import math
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
import yaml
import json

SRC = Path('/data1/mono/things/combatbench/envs/g1/baseline/supermimic/data/motions/amass_core_v1')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf')
YAML = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/amass_clips_right_front_v1.yaml')
FPS = 50.0
FRAME_KEYS = ['joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w']
TAIL_AFTER_ANCHOR = 13   # 数据要求: 尾锚点后总帧数(含 padding)
MIN_REAL_AFTER = 4       # 切割要求: 尾锚点后真实帧数下限(>=4)


def main():
    doc = yaml.safe_load(open(YAML))
    (OUT / 'clips').mkdir(parents=True, exist_ok=True)
    meta = []
    total_anchor = 0
    info = []
    for cat, c in doc['categories'].items():
        for e in c['entries']:
            name = e['id']
            d = _load_npz_validated(SRC / f'{name}.npz')
            total = d['joint_pos'].shape[0]
            fps = int(d['fps'][0])
            assert abs(fps - FPS) < 1, f'{name}: fps={fps}'
            f0 = round(e['trim_start'] * FPS)
            f1 = round(e['trim_end'] * FPS)  # 截取区间(真实数据端)
            real_avail = min(f1, total) - f0
            # 尾锚点位置 (na-1)*5 之后需 >=5 真实帧: real_avail - (na-1)*5 - 1 >= 5? 
            # 锚点帧本身占1帧,后面再跟 >=5 帧 → real_avail - (na-1)*5 >= 6
            na_want = math.ceil(e['seconds'] / 0.1 - 1e-9)
            na_max = int((real_avail - 6) // 5) + 1 if real_avail >= 6 else 0
            na = min(na_want, na_max)
            assert na > 0, f'{name}: 有效帧不足 (real_avail={real_avail})'
            nf = na * 5 + 9  # = (na-1)*5 + 1 + 13
            # 取真实帧,不足 nf 的部分用尾帧复制 padding
            real_end = min(f0 + nf, total, f1)
            real = {k: d[k][f0:real_end] for k in FRAME_KEYS if k in d}
            nreal = real_end - f0
            npad = nf - nreal
            out = {}
            for k, arr in real.items():
                if npad > 0:
                    tail = arr[-1:]
                    padshape = (npad,) + arr.shape[1:]
                    out[k] = np.concatenate([arr, np.broadcast_to(tail, padshape).copy()], axis=0)
                else:
                    out[k] = arr
            for k in d.keys():  # 非标量元数据字段全量保留(body_names/quaternion_order/...)
                if k not in FRAME_KEYS and k not in out:
                    out[k] = d[k]
            np.savez(OUT / 'clips' / f'{name}.npz', **out)
            meta.append({'name': name, 'category': cat, 'subtype': e['subtype'],
                         'src': name, 'f0': f0, 'nframes': nf, 'n_anchor': na,
                         'n_real': nreal, 'n_pad': max(0, npad), 'mirror': False})
            total_anchor += na
            if na < na_want:
                info.append((name, na_want, na))
    json.dump(meta, open(OUT / 'clips_meta.json', 'w'), indent=1)
    print(f'clips written: {len(meta)}  锚点合计: {total_anchor}  (预算 1024, 余量 {1024 - total_anchor})')
    if info:
        print('因真实帧不足缩减的 clip:')
        for nm, want, got in info:
            print(f'  {nm}: {want} -> {got}')
    else:
        print('全部 clip 按标注时长足额切出')


if __name__ == '__main__':
    main()

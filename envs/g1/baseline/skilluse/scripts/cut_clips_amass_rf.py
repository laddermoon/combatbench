"""按 amass_clips_right_front_v1.yaml 切单面右前架 AMASS clips → frame_library_amass_rf/clips/
独立新库,不覆盖 frame_library_v4。无镜像。锚点密度沿用 v4: stride=5帧(0.1s)@50fps。"""
import math
from pathlib import Path

import numpy as np
import yaml
import json

SRC = Path('/data1/mono/things/combatbench/envs/g1/baseline/supermimic/data/motions/amass_core_v1')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf')
YAML = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/amass_clips_right_front_v1.yaml')
FPS = 50.0
FRAME_KEYS = ['joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w']


def main():
    doc = yaml.safe_load(open(YAML))
    (OUT / 'clips').mkdir(parents=True, exist_ok=True)
    meta = []
    total_anchor = 0
    shortages = []
    for cat, c in doc['categories'].items():
        for e in c['entries']:
            name = e['id']
            d = np.load(SRC / f'{name}.npz')
            total = d['joint_pos'].shape[0]
            fps = int(d['fps'][0])
            assert abs(fps - FPS) < 1, f'{name}: fps={fps}'
            na = math.ceil(e['seconds'] / 0.1 - 1e-9)
            nf = na * 5 + 9
            f0 = round(e['trim_start'] * FPS)
            if f0 + nf > total:
                shortages.append((name, nf, total - f0))
            out = {}
            for k in FRAME_KEYS:
                if k not in d:
                    continue
                seg = d[k][f0:min(f0 + nf, total)]
                if seg.shape[0] < nf:
                    # 尾部物理帧不足: 重复末帧 padding 补足(静止保持)
                    pad = np.repeat(seg[-1:], nf - seg.shape[0], axis=0)
                    if k in ('joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'):
                        pad = np.zeros_like(pad)  # 速度类 padding 置零
                    seg = np.concatenate([seg, pad], axis=0)
                out[k] = seg
            out['fps'] = d['fps']
            out['joint_names'] = d['joint_names']
            np.savez(OUT / 'clips' / f'{name}.npz', **out)
            meta.append({'name': name, 'category': cat, 'subtype': e['subtype'],
                         'src': name, 'f0': f0, 'nframes': nf, 'n_anchor': na, 'mirror': False})
            total_anchor += na
    json.dump(meta, open(OUT / 'clips_meta.json', 'w'), indent=1)
    print(f'clips written: {len(meta)}  锚点合计(无镜像): {total_anchor}  (预算 1024, 超出 {total_anchor - 1024})')
    if shortages:
        print('尾部帧不足、已 padding 的 clip 数: %d' % len(shortages))



if __name__ == '__main__':
    main()

"""L2: 参考动作本身的脚底滑板量测量(纯数据,无物理仿真)。

对 v2_base 每个参考 npz:脚 body = left/right_ankle_roll_link。
支撑帧判定: 脚 z < z_low(该脚全程 z 分位数阈值) 且 |z_vel| < 0.15 m/s。
滑板速度 = 支撑帧内脚 body 的 xy 速度幅值。

产出每 clip 统计 + 汇总;回答"肉眼看到的虚滑有多少是 tracker 在忠实模仿参考"。
"""
import json
import sys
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

NPZ_DIR = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/v2_base/npz')
FEET = ['left_ankle_roll_link', 'right_ankle_roll_link']
Z_QUANTILE = 0.2      # 每脚取 z 最低 20% 的帧作为支撑候选
ZV_MAX = 0.15         # 支撑帧竖直速度上限 m/s
EDGE_SKIP = 3         # 每段连续支撑的首尾跳帧(边缘帧速度不可靠)


def per_clip(path: Path) -> dict:
    z = _load_npz_validated(path, allow_pickle=True)
    fps = float(z['fps'][0])
    names = list(z['body_names'])
    pos = z['body_pos_w']          # (T,30,3)
    vel = z['body_lin_vel_w']      # (T,30,3)
    out = {}
    for foot in FEET:
        b = names.index(foot)
        fz = pos[:, b, 2]
        fxy = np.linalg.norm(vel[:, b, :2], axis=-1)
        fz_v = np.abs(vel[:, b, 2])
        z_lo = np.quantile(fz, Z_QUANTILE)
        z_hi = z_lo + 0.04         # 支撑 = 贴近最低面 +4cm
        stance = (fz < z_hi) & (fz_v < ZV_MAX)
        # 连续段收缩: 去掉每段首尾 EDGE_SKIP 帧
        runs = []
        i = 0
        while i < len(stance):
            if stance[i]:
                j = i
                while j < len(stance) and stance[j]:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1
        idx = []
        for s, e in runs:
            lo, hi = s + EDGE_SKIP, e - EDGE_SKIP
            if hi > lo:
                idx.extend(range(lo, hi))
        if not idx:
            out[foot] = dict(stance_frames=0)
            continue
        v = fxy[idx]
        out[foot] = dict(
            stance_frames=len(idx),
            slip_mean=float(v.mean()),
            slip_p50=float(np.quantile(v, 0.5)),
            slip_p90=float(np.quantile(v, 0.9)),
            slip_max=float(v.max()),
        )
    return out


def main():
    rows = {}
    for f in sorted(NPZ_DIR.glob('*.npz')):
        rows[f.stem] = per_clip(f)
    all_slip = []
    print(f"{'clip':58s} {'stance':>6s} {'slip_mean':>9s} {'p90':>6s} {'max':>6s}")
    for name, r in rows.items():
        s = [v for foot in FEET for v in [r[foot]] if v.get('stance_frames')]
        if not s:
            continue
        m = np.mean([x['slip_mean'] for x in s])
        p9 = np.mean([x['slip_p90'] for x in s])
        mx = max(x['slip_max'] for x in s)
        all_slip.append((name, m, p9, mx))
        print(f"{name:58s} {sum(x['stance_frames'] for x in s):6d} {m:9.4f} {p9:6.4f} {mx:6.4f}")
    arr = np.array([x[1:] for x in all_slip])
    print('\n=== 汇总(全部 clip 均值)===')
    print(f'slip_mean {arr[:,0].mean():.4f} m/s | p90 {arr[:,1].mean():.4f} | max {arr[:,2].mean():.4f}')
    json.dump(rows, open(Path(__file__).parent / 'reference_skate.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

"""A/B 对比: supermimic 在 mu=0.6 vs mu=1.0 下的跟踪差异。

输入: friction_ab/mu06/rec_npz/*.npz 与 mu10 同构(由 track_render_clips.py 录制)
       + 参考真值 data/atom_skill/v2_base/npz/*.npz(同起点同帧序)
指标(逐 clip):
  - joint_rmse: 关节位置 RMSE(rad),对录制/参考公共帧
  - root_err:   骨盆位置误差(m) 均值/p95
  - foot_slip:  支撑帧脚踝 xy 速度(FK 回放 + 差分),同 L2 口径
  - report.json 的 terminated@macroN 记为摔倒
汇总: 双版本逐 clip 并排 + 均值对比。
"""
import json
import sys
from pathlib import Path

import mujoco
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

BASE = Path('/data1/mono/things/combatbench/envs/g1')
REF_DIR = BASE / 'baseline/skilluse/data/atom_skill/v2_base/npz'
RUNS = {p.name: p for p in sorted(Path(__file__).parent.glob('mu*')) if (p / 'rec_npz').exists()}
FEET = ['left_ankle_roll_link', 'right_ankle_roll_link']
FPS = 50.0
Z_BAND = 0.04
ZV_MAX = 0.15
EDGE_SKIP = 3

import re
def _xml_model():
    def inner(path):
        return re.search(r'<mujoco[^>]*>(.*)</mujoco>', Path(path).read_text(), re.S).group(1)
    g1 = BASE / '.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
    robot = inner(g1).replace('meshdir="assets"', f'meshdir="{g1.parent / "assets"}"')
    ground = inner(BASE / 'ground_flat.xml')
    return mujoco.MjModel.from_xml_string(f'<mujoco>{ground}{robot}</mujoco>')


def fk_feet(npz_path: Path, model, feet_ids, joint_names_xml):
    """kinematic replay → 每帧脚踝位置 (T,2,3)。"""
    z = _load_npz_validated(npz_path, allow_pickle=True)
    jp = z['joint_pos']                       # xml 序 (T,29)
    pos = z['body_pos_w'][:, 0, :]            # pelvis (T,3)
    quat = z['body_quat_w'][:, 0, :]          # (T,4)
    jnames = list(z['joint_names'])
    perm = [jnames.index(n) for n in joint_names_xml] if jnames != joint_names_xml else None
    d = mujoco.MjData(model)
    out = np.zeros((len(jp), len(feet_ids), 3))
    for t in range(len(jp)):
        d.qpos[:3] = pos[t]
        d.qpos[3:7] = quat[t]
        d.qpos[7:7 + jp.shape[1]] = jp[t][perm] if perm is not None else jp[t]
        mujoco.mj_forward(model, d)
        for i, bid in enumerate(feet_ids):
            out[t, i] = d.xpos[bid]
    return out


def slip_stats(foot_xyz: np.ndarray) -> dict:
    """foot_xyz (T,2,3) → 支撑帧 xy 速度统计(与 L2 同口径,速度由位置差分)。"""
    vel = np.linalg.norm(np.diff(foot_xyz[:, :, :2], axis=0) * FPS, axis=-1)  # (T-1,2)
    zv = np.abs(np.diff(foot_xyz[:, :, 2], axis=0) * FPS)                     # (T-1,2)
    res = []
    for i in range(2):
        fz = foot_xyz[1:, i, 2]
        z_lo = np.quantile(fz, 0.2)
        stance = (fz < z_lo + Z_BAND) & (zv[:, i] < ZV_MAX)
        idx = np.nonzero(stance)[0]
        if len(idx) < 5:
            continue
        # 去掉每段首尾
        keep = []
        s = idx[0]
        for k in range(1, len(idx) + 1):
            if k == len(idx) or idx[k] != idx[k - 1] + 1:
                lo, hi = s + EDGE_SKIP, idx[k - 1] - EDGE_SKIP
                if hi >= lo:
                    keep.extend(range(lo, hi + 1))
                if k < len(idx):
                    s = idx[k]
        if keep:
            v = vel[keep, i]
            res.append(dict(mean=float(v.mean()), p90=float(np.quantile(v, 0.9))))
    if not res:
        return dict(mean=float('nan'), p90=float('nan'))
    return dict(mean=float(np.mean([r['mean'] for r in res])),
                p90=float(np.mean([r['p90'] for r in res])))


def main():
    model = _xml_model()
    jnx = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]
    feet_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f) for f in FEET]

    reports = {k: json.load(open(v / 'report.json'))['clips'] if (v / 'report.json').exists() else {}
               for k, v in RUNS.items()}
    clips = sorted(p.stem for p in (RUNS['mu06'] / 'rec_npz').glob('*.npz'))
    rows = []
    tags = list(RUNS.keys())
    for c in clips:
        row = {'clip': c}
        ref = _load_npz_validated(REF_DIR / f'{c}.npz', allow_pickle=True) if (REF_DIR / f'{c}.npz').exists() else None
        for tag in tags:
            p = RUNS[tag] / 'rec_npz' / f'{c}.npz'
            r = reports[tag].get(c, '')
            row[f'{tag}_status'] = r
            if not p.exists() or 'ok' not in str(r) and 'terminated' not in str(r):
                continue
            z = _load_npz_validated(p, allow_pickle=True)
            n = min(len(z['joint_pos']), len(ref['joint_pos'])) if ref is not None else len(z['joint_pos'])
            if ref is not None:
                jerr = np.sqrt(((z['joint_pos'][:n] - ref['joint_pos'][:n]) ** 2).mean(axis=1))
                rerr = np.linalg.norm(z['body_pos_w'][:n, 0] - ref['body_pos_w'][:n, 0], axis=-1)
                row[f'{tag}_jrmse'] = float(jerr.mean())
                row[f'{tag}_jrmse_p95'] = float(np.quantile(jerr, 0.95))
                row[f'{tag}_rerr'] = float(rerr.mean())
                row[f'{tag}_rerr_p95'] = float(np.quantile(rerr, 0.95))
            feet = fk_feet(p, model, feet_ids, jnx)
            ss = slip_stats(feet)
            row[f'{tag}_slip'] = ss['mean']
            row[f'{tag}_slip_p90'] = ss['p90']
        rows.append(row)

    short = {t: t.replace('mu', '').replace('0', '06').replace('1', '10').replace('2', '20') for t in tags}
    print(f"{'clip':52s} | {'jrmse':>{7*len(tags)}s} | {'rerr':>{7*len(tags)}s} | {'slip':>{7*len(tags)}s} | status")
    print(f"{'':52s} | " + ' '.join(f'{short[t]:>6s}' for t in tags) + ' | '
          + ' '.join(f'{short[t]:>6s}' for t in tags) + ' | '
          + ' '.join(f'{short[t]:>6s}' for t in tags) + ' | ' + '/'.join(short[t] for t in tags))
    agg = {k: [] for k in ('jrmse', 'rerr', 'slip')}
    for row in rows:
        vals = {k: [row.get(f'{t}_{k}') for t in tags] for k in ('jrmse', 'rerr', 'slip')}
        for k, v in vals.items():
            for i, x in enumerate(v):
                if x is not None and not (isinstance(x, float) and np.isnan(x)):
                    agg[k].append((i, x))
        status = '/'.join(str(row.get(f'{t}_status', ''))[:14] for t in tags)
        print(f"{row['clip'][:52]:52s} | "
              + ' '.join(_f(x) for x in vals['jrmse']) + ' | '
              + ' '.join(_f(x) for x in vals['rerr']) + ' | '
              + ' '.join(_f(x) for x in vals['slip']) + f' | {status}')
    print('\n=== 均值(' + ' / '.join(tags) + ')===')
    for k in agg:
        means = [np.mean([x for i, x in agg[k] if i == j]) if any(i == j for i, _ in agg[k]) else float('nan')
                 for j in range(len(tags))]
        print(f"{k:10s}: " + ' / '.join(f'{m:.4f}' for m in means))
    json.dump(rows, open(Path(__file__).parent / 'ab_compare.json', 'w'), indent=1, default=str)


def _f(x):
    return f'{x:6.3f}' if x is not None and not (isinstance(x, float) and np.isnan(x)) else '     -'


if __name__ == '__main__':
    main()

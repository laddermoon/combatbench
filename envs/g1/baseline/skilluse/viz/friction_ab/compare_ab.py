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

BASE = Path('/data1/mono/things/combatbench/envs/g1')
REF_DIR = BASE / 'baseline/skilluse/data/atom_skill/v2_base/npz'
RUNS = {'mu06': Path(__file__).parent / 'mu06', 'mu10': Path(__file__).parent / 'mu10'}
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
    z = np.load(npz_path, allow_pickle=True)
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
    for c in clips:
        row = {'clip': c}
        ref = np.load(REF_DIR / f'{c}.npz', allow_pickle=True) if (REF_DIR / f'{c}.npz').exists() else None
        for tag in ('mu06', 'mu10'):
            p = RUNS[tag] / 'rec_npz' / f'{c}.npz'
            r = reports[tag].get(c, '')
            row[f'{tag}_status'] = r
            if not p.exists() or 'ok' not in str(r) and 'terminated' not in str(r):
                continue
            z = np.load(p, allow_pickle=True)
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

    hdr = f"{'clip':52s} | {'jrmse':>13s} | {'rerr':>13s} | {'slip_mean':>13s} | status"
    print(hdr + f"{'':>8s}")
    print(f"{'':52s} | {'06':>6s} {'10':>6s} | {'06':>6s} {'10':>6s} | {'06':>6s} {'10':>6s} | 06 / 10")
    agg = {k: [] for k in ('jrmse', 'rerr', 'slip', 'slip_p90')}
    for row in rows:
        def g(k):
            a, b = row.get(f'mu06_{k}'), row.get(f'mu10_{k}')
            return a, b
        j6, j10 = g('jrmse'); r6, r10 = g('rerr'); s6, s10 = g('slip')
        for k, v in (('jrmse', (j6, j10)), ('rerr', (r6, r10)), ('slip', (s6, s10))):
            for i, x in enumerate(v):
                if x is not None and not (isinstance(x, float) and np.isnan(x)):
                    agg[k].append((i, x))
        print(f"{row['clip'][:52]:52s} | "
              f"{_f(j6)} {_f(j10)} | {_f(r6)} {_f(r10)} | {_f(s6)} {_f(s10)} | "
              f"{str(row.get('mu06_status',''))[:16]} / {str(row.get('mu10_status',''))[:16]}")
    print('\n=== 均值(mu06 / mu10)===')
    for k in agg:
        a = np.mean([x for i, x in agg[k] if i == 0]) if any(i == 0 for i, _ in agg[k]) else float('nan')
        b = np.mean([x for i, x in agg[k] if i == 1]) if any(i == 1 for i, _ in agg[k]) else float('nan')
        print(f'{k:10s}: {a:.4f} / {b:.4f}')
    json.dump(rows, open(Path(__file__).parent / 'ab_compare.json', 'w'), indent=1, default=str)


def _f(x):
    return f'{x:6.3f}' if x is not None and not (isinstance(x, float) and np.isnan(x)) else '     -'


if __name__ == '__main__':
    main()

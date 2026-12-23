"""Parallel build: cache/ik_full/*.npz -> motions_mjcf/amass_full_v1/

Per-clip math identical to build_mjlab_npz.py (resample 30->50,
mirror, FK velocities on mjlab g1.xml) but multiprocessed and reading
the full-AMASS cache. Idempotent (skips existing outputs).

Run:
  OMP_NUM_THREADS=1 envs/g1/.venv/bin/python /data1/dev/amass_full/build_full.py [--workers N] [--limit N]
"""
import argparse, json, multiprocessing as mp, pathlib, sys, time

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

COMBATBENCH = pathlib.Path('/data1/mono/things/combatbench')
CACHE_DIR = COMBATBENCH / 'envs/g1/baseline/data/amass/cache/ik_full'
OUT_DIR = COMBATBENCH / 'envs/g1/baseline/data/amass/motions_mjcf/amass_full_v1'
MJLAB_G1_XML = (COMBATBENCH / 'envs/g1/.venv/lib/python3.11'
                / 'site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml')
sys.path.insert(0, str(COMBATBENCH / 'envs/g1'))
from motion_npz_contract import PROVENANCE_GENERATED_V2, SCHEMA_V2

SRC_FPS = 30
TGT_FPS = 50
SCHEMA = SCHEMA_V2

_G = {}


def worker_init():
    import mujoco
    from mjlab_robostriker.motion import MJCF_BODY_NAMES, MJCF_JOINT_NAMES
    mm = mujoco.MjModel.from_xml_path(str(MJLAB_G1_XML))
    dd = mujoco.MjData(mm)
    perm, sign = [], []
    for n in MJCF_JOINT_NAMES:
        if 'left' in n:
            tgt = n.replace('left', 'right')
        elif 'right' in n:
            tgt = n.replace('right', 'left')
        else:
            tgt = n
        perm.append(MJCF_JOINT_NAMES.index(tgt))
        if 'pitch' in n:
            sign.append(1.0)
        elif 'roll' in n or 'yaw' in n:
            sign.append(-1.0)
        else:
            sign.append(1.0)
    _G.update(mm=mm, dd=dd, perm=np.array(perm), sign=np.array(sign),
              mjcf_body=list(MJCF_BODY_NAMES), mjcf_joint=list(MJCF_JOINT_NAMES),
              mujoco=mujoco)


def mirror_qpos(root_pos, root_quat_wxyz, joint_pos, perm, sign):
    rp = root_pos.copy()
    rp[:, 1] *= -1.0
    rq = root_quat_wxyz.copy()
    rq[:, 1] *= -1.0
    rq[:, 3] *= -1.0
    jp = joint_pos[:, perm] * sign[None]
    return rp, rq, jp.astype(np.float32)


def _slerp_wxyz(q0, q1, a):
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        out = q0 + a * (q1 - q0)
    else:
        th = np.arccos(np.clip(d, -1.0, 1.0))
        out = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return out / np.linalg.norm(out)


def resample(root_pos, root_quat, joint_pos, src_fps, tgt_fps):
    T = len(root_pos)
    dur = (T - 1) / src_fps
    n = int(np.floor(dur * tgt_fps)) + 1
    rp = np.empty((n, 3))
    rq = np.empty((n, 4))
    jp = np.empty((n, joint_pos.shape[1]))
    for k in range(n):
        f = k * src_fps / tgt_fps
        i0 = min(int(f), T - 1)
        i1 = min(i0 + 1, T - 1)
        a = f - i0
        rp[k] = (1 - a) * root_pos[i0] + a * root_pos[i1]
        rq[k] = _slerp_wxyz(root_quat[i0], root_quat[i1], a)
        jp[k] = (1 - a) * joint_pos[i0] + a * joint_pos[i1]
    return rp, rq, jp


def assemble(root_pos, root_quat, joint_pos, fps):
    mujoco, mm, dd = _G['mujoco'], _G['mm'], _G['dd']
    nb = len(_G['mjcf_body'])
    T = len(root_pos)
    nq, nv = mm.nq, mm.nv
    qpos = np.zeros((T, nq))
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = root_quat
    qpos[:, 7:] = joint_pos
    qvel = np.zeros((T, nv))
    dt = 1.0 / fps
    for t in range(T):
        if t == 0:
            t0, t1 = 0, 1
        elif t == T - 1:
            t0, t1 = T - 2, T - 1
        else:
            t0, t1 = t - 1, t + 1
        span = (t1 - t0) * dt
        mujoco.mj_differentiatePos(mm, qvel[t], span, qpos[t0], qpos[t1])
    body_pos = np.zeros((T, nb, 3), np.float32)
    body_quat = np.zeros((T, nb, 4), np.float32)
    body_lin = np.zeros((T, nb, 3), np.float32)
    body_ang = np.zeros((T, nb, 3), np.float32)
    for t in range(T):
        dd.qpos[:] = qpos[t]
        dd.qvel[:] = qvel[t]
        mujoco.mj_forward(mm, dd)
        body_pos[t] = dd.xpos[1:nb + 1]
        body_quat[t] = dd.xquat[1:nb + 1]
        body_ang[t] = dd.cvel[1:nb + 1, 0:3]
        cvel_lin = dd.cvel[1:nb + 1, 3:6]
        body_lin[t] = cvel_lin - np.cross(
            body_ang[t], dd.subtree_com[1][None, :] - dd.xipos[1:nb + 1])
    return (joint_pos.astype(np.float32), qvel[:, 6:].astype(np.float32).copy(),
            body_pos, body_quat, body_lin, body_ang)


def write_npz(out, fps, arrays, meta):
    joint_pos, joint_vel, body_pos, body_quat, body_lin, body_ang = arrays
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp,
        fps=np.asarray([fps], np.int64),
        joint_pos=joint_pos, joint_vel=joint_vel,
        body_pos_w=body_pos, body_quat_w=body_quat,
        body_lin_vel_w=body_lin, body_ang_vel_w=body_ang,
        joint_names=np.asarray(_G['mjcf_joint']),
        body_names=np.asarray(_G['mjcf_body']),
        ordering_convention=np.asarray('mjcf'),
        quaternion_convention=np.asarray('wxyz'),
        linear_velocity_semantics=np.asarray('body_com_lin_vel_w'),
        angular_velocity_semantics=np.asarray('body_com_ang_vel_w'),
        schema_version=np.asarray(SCHEMA),
        velocity_provenance=np.asarray(PROVENANCE_GENERATED_V2),
        source_file=np.asarray(meta.get('src_amass', '')),
        clip_meta_json=np.asarray(json.dumps(meta)))
    tmp.rename(out)


def process(task):
    cache_path = pathlib.Path(task)
    try:
        z = _load_npz_validated(cache_path, allow_pickle=True)
        meta = json.loads(str(z['meta_json']))
        cid = meta['clip_id']
        if (OUT_DIR / f'{cid}.npz').exists() and (OUT_DIR / f'{cid}_mirror.npz').exists():
            return ('skip', cid, '')
        rp, rq, jp = resample(z['root_pos'], z['root_quat'], z['joint_pos'],
                              SRC_FPS, TGT_FPS)
        for variant, (vrp, vrq, vjp), mirrored in (
                (cid, (rp, rq, jp), False),
                (f'{cid}_mirror', mirror_qpos(rp, rq, jp, _G['perm'], _G['sign']), True)):
            arrays = assemble(vrp, vrq, vjp, TGT_FPS)
            m = dict(meta)
            m['mirrored'] = mirrored
            m['mirror_of'] = cid if mirrored else None
            m['resample'] = f'{SRC_FPS}->{TGT_FPS}fps lerp/slerp'
            write_npz(OUT_DIR / f'{variant}.npz', TGT_FPS, arrays, m)
        return ('ok', cid, '')
    except Exception as e:
        return ('fail', cache_path.name, f'{type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    caches = sorted(CACHE_DIR.glob('*.npz'))
    caches = [c for c in caches if not c.name.startswith('.tmp')]
    if args.limit:
        caches = caches[:args.limit]
    print(f'cache clips: {len(caches)}, workers {args.workers}', flush=True)
    t0 = time.time()
    stats = {'ok': 0, 'skip': 0, 'fail': 0}
    fails = []
    with mp.Pool(args.workers, initializer=worker_init) as pool:
        for i, (status, cid, err) in enumerate(
                pool.imap_unordered(process, [str(c) for c in caches], chunksize=1)):
            stats[status] += 1
            if status == 'fail':
                fails.append((cid, err))
            if (i + 1) % 500 == 0 or i + 1 == len(caches):
                el = time.time() - t0
                rate = (i + 1) / el
                print(f'[{i+1}/{len(caches)}] {rate:.1f}/s eta {(len(caches)-i-1)/max(rate,1e-9)/60:.1f}min '
                      f'ok={stats["ok"]} skip={stats["skip"]} fail={stats["fail"]}', flush=True)
    print(f'DONE in {(time.time()-t0)/60:.1f}min: {stats}', flush=True)
    if fails:
        with open('/data1/dev/amass_full/build_fails.json', 'w') as f:
            json.dump(fails, f, indent=1)
        print(f'{len(fails)} failures -> build_fails.json', flush=True)


if __name__ == '__main__':
    main()

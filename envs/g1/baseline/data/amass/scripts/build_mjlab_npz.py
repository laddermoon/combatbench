"""Assemble intermediate IK qpos -> mjlab_motion_npz_v2 clips.

Stage 2 of the amass-core pipeline. For every cache/ik/*.npz:

  1. resample 30fps -> 50fps (lerp pos/joints, slerp root quat)
  2. mirror across the x-z plane (left-right swap) -> <clip_id>_mirror
  3. finite-difference velocities on the 50Hz grid (mj_differentiatePos
     for the freejoint, centered diff for hinges)
  4. mj_forward per frame on the mjlab g1.xml -> body_pos/quat/vel in
     MJCF body order, correct by construction for both variants
  5. write motions_mjcf/amass_core_v1/<clip_id>.npz in the
     mjlab_motion_npz_v2 schema (same as robostriker)

Run with the g1 venv:
  envs/g1/.venv/bin/python envs/g1/baseline/data/amass/scripts/build_mjlab_npz.py [--only SUBSTR]
"""
import argparse, hashlib, json, pathlib, sys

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

HERE = pathlib.Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[0]                          # baseline/data/amass
COMBATBENCH = HERE.parents[5]
MJLAB_G1_XML = (COMBATBENCH / 'envs' / 'g1' / '.venv' / 'lib' / 'python3.11'
                / 'site-packages' / 'mjlab' / 'asset_zoo' / 'robots'
                / 'unitree_g1' / 'xmls' / 'g1.xml')
sys.path.insert(0, str(COMBATBENCH / 'envs' / 'g1'))
from mjlab_robostriker.motion import MJCF_BODY_NAMES, MJCF_JOINT_NAMES  # noqa: E402
from motion_npz_contract import PROVENANCE_GENERATED_V2, SCHEMA_V2  # noqa: E402

SRC_FPS = 30
TGT_FPS = 50
OUT_DIR = DATA_ROOT / 'motions_mjcf' / 'amass_core_v1'
SCHEMA = SCHEMA_V2

# ---- mirror map: swap left<->right, flip roll/yaw, keep pitch ----
# axes: pitch=y keep, roll=x flip, yaw=z flip; waist central: same rule,
# no swap. Verified physically: mirror across x-z plane (normal=y) —
# forward stays forward, left/right swap.


def build_mirror_perm(joint_names):
    perm, sign = [], []
    for n in joint_names:
        if 'left' in n:
            tgt = n.replace('left', 'right')
        elif 'right' in n:
            tgt = n.replace('right', 'left')
        else:
            tgt = n                                # waist_*
        perm.append(joint_names.index(tgt))
        if 'pitch' in n:
            sign.append(1.0)
        elif 'roll' in n or 'yaw' in n:
            sign.append(-1.0)
        else:                                      # knee/elbow hinge = pitch family (axis 0 1 0)
            sign.append(1.0)
    return np.array(perm), np.array(sign)


def mirror_qpos(root_pos, root_quat_wxyz, joint_pos, perm, sign):
    """Mirror across the x-z plane (normal = y): p -> (x,-y,z),
    q(wxyz) -> (w,-x,y,-z), joints left<->right with sign flips."""
    rp = root_pos.copy()
    rp[:, 1] *= -1.0
    rq = root_quat_wxyz.copy()
    rq[:, 1] *= -1.0                               # qx
    rq[:, 3] *= -1.0                               # qz
    jp = joint_pos[:, perm] * sign[None]
    return rp, rq, jp.astype(np.float32)


def _slerp_wxyz(q0, q1, a):
    q0, q1 = np.asarray(q0, np.float64), np.asarray(q1, np.float64)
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
    """lerp/slerp onto the tgt grid. 30->50: step 0.6 src frames."""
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


def assemble(mm, dd, root_pos, root_quat, joint_pos, fps):
    """FK per frame on the mjlab model -> all mjlab_motion_npz_v2 arrays.

    Velocities: qvel from centered finite differences consistent with
    freejoint semantics via mj_differentiatePos, then cvel after
    mj_forward = body COM velocity in world frame (matches the
    body_com_lin_vel_w semantics downstream consumers expect).
    """
    T = len(root_pos)
    nq, nv = mm.nq, mm.nv
    qpos = np.zeros((T, nq))
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = root_quat
    qpos[:, 7:] = joint_pos

    # velocities on the stored grid (centered diff, endpoints 1-sided)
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

    nb = len(MJCF_BODY_NAMES)
    body_pos = np.zeros((T, nb, 3), np.float32)
    body_quat = np.zeros((T, nb, 4), np.float32)
    body_lin = np.zeros((T, nb, 3), np.float32)
    body_ang = np.zeros((T, nb, 3), np.float32)
    joint_vel = qvel[:, 6:].astype(np.float32).copy()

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
    return (joint_pos.astype(np.float32), joint_vel, body_pos, body_quat,
            body_lin, body_ang)


def write_npz(out, fps, arrays, meta):
    joint_pos, joint_vel, body_pos, body_quat, body_lin, body_ang = arrays
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        fps=np.asarray([fps], np.int64),
        joint_pos=joint_pos, joint_vel=joint_vel,
        body_pos_w=body_pos, body_quat_w=body_quat,
        body_lin_vel_w=body_lin, body_ang_vel_w=body_ang,
        joint_names=np.asarray(MJCF_JOINT_NAMES),
        body_names=np.asarray(MJCF_BODY_NAMES),
        ordering_convention=np.asarray('mjcf'),
        quaternion_convention=np.asarray('wxyz'),
        linear_velocity_semantics=np.asarray('body_com_lin_vel_w'),
        angular_velocity_semantics=np.asarray('body_com_ang_vel_w'),
        schema_version=np.asarray(SCHEMA),
        velocity_provenance=np.asarray(PROVENANCE_GENERATED_V2),
        source_file=np.asarray(meta.get('src_amass', '')),
        clip_meta_json=np.asarray(json.dumps(meta)),
    )


def process(cache_path, mm, dd, perm, sign):
    z = _load_npz_validated(cache_path, allow_pickle=True)
    meta = json.loads(str(z['meta_json']))
    cid = meta['clip_id']
    rp, rq, jp = resample(z['root_pos'], z['root_quat'], z['joint_pos'],
                          SRC_FPS, TGT_FPS)
    results = {}
    for variant, (vrp, vrq, vjp), mirrored in (
            (cid, (rp, rq, jp), False),
            (f'{cid}_mirror', mirror_qpos(rp, rq, jp, perm, sign), True)):
        arrays = assemble(mm, dd, vrp, vrq, vjp, TGT_FPS)
        m = dict(meta)
        m['mirrored'] = mirrored
        m['mirror_of'] = cid if mirrored else None
        m['resample'] = f'{SRC_FPS}->{TGT_FPS}fps lerp/slerp'
        out = OUT_DIR / f'{variant}.npz'
        write_npz(out, TGT_FPS, arrays, m)
        results[variant] = {'T': len(arrays[0]), 'path': str(out)}
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    args = ap.parse_args()

    mm = mujoco.MjModel.from_xml_path(str(MJLAB_G1_XML))
    dd = mujoco.MjData(mm)
    perm, sign = build_mirror_perm(list(MJCF_JOINT_NAMES))
    # sanity: perm is a bijection
    assert sorted(perm) == list(range(29))

    caches = sorted((DATA_ROOT / 'cache' / 'ik').glob('*.npz'))
    if args.only:
        caches = [c for c in caches if args.only in c.stem]
    if not caches:
        raise FileNotFoundError('no cache/ik clips — run retarget_core.py first')

    manifest = {'schema': SCHEMA, 'fps': TGT_FPS,
                'joint_order': list(MJCF_JOINT_NAMES),
                'body_order': list(MJCF_BODY_NAMES), 'clips': {}}
    fails = []
    for c in caches:
        try:
            res = process(c, mm, dd, perm, sign)
            for variant, r in res.items():
                manifest['clips'][variant] = {
                    'frames': r['T'],
                    'sha256': hashlib.sha256(
                        pathlib.Path(r['path']).read_bytes()).hexdigest()}
            print(f'[OK] {c.stem} (+mirror) T={list(res.values())[0]["T"]}',
                  flush=True)
        except Exception as e:
            fails.append((c.stem, str(e)))
            print(f'[FAIL] {c.stem}: {e}', flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_ROOT / 'motions_mjcf' / 'amass_core_v1_manifest.json').write_text(
        json.dumps(manifest, indent=1, sort_keys=True))
    print(f'DONE: {len(manifest["clips"])} npz '
          f'({len(manifest["clips"]) // 2} clips + mirrors), '
          f'{len(fails)} failures')


if __name__ == '__main__':
    main()

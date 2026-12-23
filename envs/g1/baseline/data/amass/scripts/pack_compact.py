"""Pack mjlab_motion_npz_v1 clips -> USM compact fp16 library (.pt).

ref layout (71 dims, matching MotionLib.compact contract):
  0:3   root pos (pelvis origin, world)
  3:7   root quat wxyz
  7:36  joint pos in G1_JOINT_NAMES order
  36:39 root lin vel world   — finite diff of root pos (MotionLib semantics)
  39:42 root ang vel world   — so3 log central diff (MotionLib semantics)
  42:71 joint vel            — finite diff

Velocities are recomputed by finite differences on the 50Hz grid rather
than taken from the npz FK arrays: this exactly replicates what the
non-compact MotionLib CSV path computes, so training inputs are
bit-identical-in-spirit to the validated 430-clip pipeline.

Run: envs/g1/.venv/bin/python pack_compact.py --npz-dir <dir> --out <pt> [--workers N]
"""
import argparse, json, math, multiprocessing as mp, pathlib, time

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

REF_DIM = 71
CONTROL_DT = 0.02

G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def quat_to_mat_wxyz(q):
    """(T,4) wxyz -> (T,3,3)"""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def so3_log(R):
    """(N,3,3) -> (N,3) rotation vectors (vee of log)."""
    cos_theta = (np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    vee = np.stack([R[:, 2, 1] - R[:, 1, 2],
                    R[:, 0, 2] - R[:, 2, 0],
                    R[:, 1, 0] - R[:, 0, 1]], axis=1)
    out = np.zeros_like(vee)
    small = theta < 1e-8
    # general case: theta/(2 sin theta) * vee
    scale = np.where(np.sin(theta) > 1e-12, theta / (2.0 * np.sin(theta)), 0.5)
    out = vee * scale[:, None]
    # small-angle: vee/2 ~ log
    out[small] = vee[small] / 2.0
    return out


def fd_central(v, dt):
    g = np.zeros_like(v)
    if len(v) < 2:
        return g
    g[1:-1] = (v[2:] - v[:-2]) / (2 * dt)
    g[0] = (v[1] - v[0]) / dt
    g[-1] = (v[-1] - v[-2]) / dt
    return g


def clip_ref(path):
    """-> (T,71) float64 or raises. Mirrors MotionLib non-compact semantics."""
    with _load_npz_validated(path) as d:
        fps = float(d['fps'][0])
        if not math.isclose(fps, 50.0):
            raise ValueError(f'fps {fps}')
        body_names = [str(n) for n in d['body_names']]
        pelvis = body_names.index('pelvis')
        joint_names = [str(n) for n in d['joint_names']]
        order = [joint_names.index(n) for n in G1_JOINT_NAMES]
        root_p = np.asarray(d['body_pos_w'][:, pelvis], dtype=np.float64)
        root_q = np.asarray(d['body_quat_w'][:, pelvis], dtype=np.float64)   # wxyz
        q = np.asarray(d['joint_pos'][:, order], dtype=np.float64)
    root_q = root_q / np.linalg.norm(root_q, axis=1, keepdims=True)
    T = len(root_p)
    if T < 2:
        raise ValueError('clip too short')
    R = quat_to_mat_wxyz(root_q)
    lin = fd_central(root_p, CONTROL_DT)
    qd = fd_central(q, CONTROL_DT)
    ang = np.zeros((T, 3))
    if T >= 3:
        rel = R[2:] @ np.transpose(R[:-2], (0, 2, 1))
        ang[1:-1] = so3_log(rel) / (2 * CONTROL_DT)
        ang[0] = so3_log((R[1] @ R[0].T)[None])[0] / CONTROL_DT
        ang[-1] = so3_log((R[-1] @ R[-2].T)[None])[0] / CONTROL_DT
    else:
        ang[0] = 0.0
        ang[-1] = 0.0
    ref = np.concatenate([root_p, root_q, q, lin, ang, qd], axis=1)
    assert ref.shape == (T, REF_DIM)
    return ref


def work(path):
    try:
        ref = clip_ref(path)
        if not np.isfinite(ref).all():
            return ('fail', path, 'non-finite', None)
        c = ref.astype(np.float16)
        if not np.isfinite(c).all():
            return ('fail', path, 'fp16 overflow', None)
        return ('ok', path, '', c)
    except Exception as e:
        return ('fail', path, f'{type(e).__name__}: {e}', None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz-dir', required=True, nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    import torch
    files = []
    for d in args.npz_dir:
        files += sorted(pathlib.Path(d).glob('*.npz'))
    if args.limit:
        files = files[:args.limit]
    print(f'clips: {len(files)}', flush=True)
    t0 = time.time()
    results, fails = [], []
    with mp.Pool(args.workers) as pool:
        for i, (status, path, err, ref) in enumerate(
                pool.imap(work, [str(f) for f in files], chunksize=4)):
            if status == 'ok':
                results.append((pathlib.Path(path).stem, ref))
            else:
                fails.append((pathlib.Path(path).stem, err))
            if (i + 1) % 2000 == 0 or i + 1 == len(files):
                print(f'[{i+1}/{len(files)}] {(i+1)/(time.time()-t0):.1f}/s '
                      f'ok={len(results)} fail={len(fails)}', flush=True)
    # preserve sorted file order regardless of completion order
    order = {pathlib.Path(f).stem: k for k, f in enumerate(files)}
    results.sort(key=lambda x: order[x[0]])
    names, starts, lengths = [], [], []
    total = 0
    for name, ref in results:
        names.append(name)
        starts.append(total)
        lengths.append(len(ref))
        total += len(ref)
    reference = torch.empty((total, REF_DIM), dtype=torch.float16)
    for (name, ref), start in zip(results, starts):
        reference[start:start + len(ref)] = torch.from_numpy(ref)
    payload = {'ref': reference, 'names': names, 'starts': starts, 'lengths': lengths}
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out) + '.tmp')
    pathlib.Path(str(out) + '.tmp').rename(out)
    gb = reference.numel() * 2 / 1e9
    print(f'SAVED {out}: {len(names)} clips, {total} frames ({total*CONTROL_DT/3600:.1f}h), '
          f'{gb:.2f} GB fp16, {len(fails)} failed, {(time.time()-t0)/60:.1f}min', flush=True)
    if fails:
        with open('/data1/dev/amass_full/pack_fails.json', 'w') as f:
            json.dump(fails, f, indent=1)
        print('failures -> pack_fails.json')


if __name__ == '__main__':
    main()

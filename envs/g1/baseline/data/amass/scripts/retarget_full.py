"""Parallel full-AMASS retarget: 17,974 clips -> cache/ik_full/*.npz

Same per-clip math as retarget_core.py (GMR/mink IK, 30fps, ground
calibration) but:
  - clip_id auto-generated from relative path (no curated manifest)
  - multiprocessing worker pool (OMT threads must be 1 — set in env)
  - idempotent: skips clips whose output already exists
  - output dir: envs/g1/baseline/data/amass/cache/ik_full/

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  mocap/gmr/.venv/bin/python /data1/dev/amass_full/retarget_full.py \
      [--workers N] [--limit N] [--only SUBSTR]
"""
import argparse, json, multiprocessing as mp, pathlib, re, sys, time

import numpy as np

COMBATBENCH = pathlib.Path('/data1/mono/things/combatbench')
GMR_ROOT = COMBATBENCH / 'mocap' / 'gmr'
sys.path.insert(0, str(GMR_ROOT))

MOCAP_AMASS = COMBATBENCH / 'mocap' / 'amass'
AMASS_ROOTS = [MOCAP_AMASS / 'smplx_gender_specific',
               MOCAP_AMASS / 'smplx_from_smplh']
SMPLX_FOLDER = GMR_ROOT / 'assets' / 'body_models'
MJLAB_G1_XML = (COMBATBENCH / 'envs' / 'g1' / '.venv' / 'lib' / 'python3.11'
                / 'site-packages' / 'mjlab' / 'asset_zoo' / 'robots'
                / 'unitree_g1' / 'xmls' / 'g1.xml')
OUT_DIR = COMBATBENCH / 'envs' / 'g1' / 'baseline' / 'data' / 'amass' / 'cache' / 'ik_full'
TGT_FPS = 30
BURN_IN = 10
FOOT_BODIES = ('left_ankle_roll_link', 'right_ankle_roll_link')


def make_clip_id(rel):
    """'CMU/13/13_17_poses.npz' -> 'cmu_13_13_17_poses' (unique, stable)."""
    s = rel[:-4] if rel.endswith('.npz') else rel
    s = re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')
    return s


def enumerate_clips():
    clips = {}
    for root in AMASS_ROOTS:
        for p in sorted(root.rglob('*.npz')):
            rel = str(p.relative_to(root))
            if rel in clips:
                raise RuntimeError(f'dup rel path across roots: {rel}')
            clips[rel] = p
    out, seen = [], set()
    for rel, p in sorted(clips.items()):
        cid = make_clip_id(rel)
        base, k = cid, 2
        while cid in seen:                      # deterministic dedupe
            cid = f'{base}_x{k}'
            k += 1
        seen.add(cid)
        out.append((str(p), rel, cid))
    return out


# ---------------- worker ----------------

_G = {}

def worker_init():
    import mujoco
    mm = mujoco.MjModel.from_xml_path(str(MJLAB_G1_XML))
    dd = mujoco.MjData(mm)
    # sole probe
    entries = []
    foot_ids = {mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in FOOT_BODIES}
    for g in range(mm.ngeom):
        if mm.geom_bodyid[g] in foot_ids and \
                mm.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            entries.append((g, float(mm.geom_size[g][1]),
                            float(mm.geom_size[g][0])))
    _G['mm'], _G['dd'] = mm, dd
    _G['entries'] = entries
    _G['foot_bids'] = sorted(foot_ids)


def sole_z(data, entries):
    out = []
    for g, h, r in entries:
        c = data.geom_xpos[g]
        a = data.geom_xmat[g].reshape(3, 3)[:, 2]
        z = min(c[2] + h * a[2], c[2] - h * a[2]) - r
        out.append(z)
    return float(min(out))


def ground_calibrate(qpos, fps):
    import mujoco
    mm, dd, entries = _G['mm'], _G['dd'], _G['entries']
    T = len(qpos)
    sole = np.zeros(T)
    for t in range(T):
        dd.qpos[:] = qpos[t]
        mujoco.mj_forward(mm, dd)
        sole[t] = sole_z(dd, entries)
    spd = np.abs(np.gradient(sole, 1.0 / fps))
    stance = (sole < 0.06) & (spd < 1.0)
    if stance.sum() < 5:
        return 0.0
    return float(np.clip(-np.median(sole[stance]), -0.12, 0.12))


def process_clip(task):
    npz_path, rel, cid = task
    out = OUT_DIR / f'{cid}.npz'
    if out.exists():
        return ('skip', cid, 0, 0.0, '')
    try:
        from general_motion_retargeting import GeneralMotionRetargeting as GMR
        from general_motion_retargeting.utils.smpl import (
            get_smplx_data_offline_fast, load_smplx_file)
        smplx_data, body_model, smplx_output, h = load_smplx_file(
            npz_path, str(SMPLX_FOLDER))
        frames, fps = get_smplx_data_offline_fast(
            smplx_data, body_model, smplx_output, tgt_fps=TGT_FPS)
        rt = GMR(actual_human_height=h, src_human='smplx', tgt_robot='unitree_g1')
        for _ in range(BURN_IN):
            rt.retarget(frames[0])
        qpos = np.asarray([rt.retarget(f) for f in frames], np.float32)
        dz = ground_calibrate(qpos, fps)
        qpos[:, 2] += dz
        meta = {'clip_id': cid, 'labels': ['full_amass'], 'split': 'train',
                'src_amass': rel, 'ground_calib_dz': dz,
                'ik_config': 'smplx_to_g1.json (upstream)'}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp = OUT_DIR / f'.tmp_{cid}.npz'
        np.savez(tmp,
                 root_pos=qpos[:, :3].astype(np.float32),
                 root_quat=qpos[:, 3:7].astype(np.float32),
                 joint_pos=qpos[:, 7:].astype(np.float32),
                 fps=np.array([fps], np.int64),
                 meta_json=np.array(json.dumps(meta)))
        tmp.rename(out)
        return ('ok', cid, len(qpos), dz, '')
    except Exception as e:
        return ('fail', cid, 0, 0.0, f'{type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=140)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', default=None)
    args = ap.parse_args()

    clips = enumerate_clips()
    if args.only:
        clips = [c for c in clips if args.only in c[2]]
    if args.limit:
        clips = clips[:args.limit]
    print(f'total clips: {len(clips)}, workers: {args.workers}', flush=True)

    t0 = time.time()
    stats = {'ok': 0, 'skip': 0, 'fail': 0}
    fails = []
    with mp.Pool(args.workers, initializer=worker_init) as pool:
        for i, res in enumerate(pool.imap_unordered(process_clip, clips, chunksize=1)):
            status, cid, T, dz, err = res
            stats[status] += 1
            if status == 'fail':
                fails.append((cid, err))
            if (i + 1) % 200 == 0 or i + 1 == len(clips):
                el = time.time() - t0
                rate = (i + 1) / el
                eta = (len(clips) - i - 1) / max(rate, 1e-9)
                print(f'[{i+1}/{len(clips)}] {rate:.1f} clips/s eta {eta/60:.1f}min '
                      f'ok={stats["ok"]} skip={stats["skip"]} fail={stats["fail"]}', flush=True)
    print(f'DONE in {(time.time()-t0)/60:.1f} min: {stats}', flush=True)
    if fails:
        with open('/data1/dev/amass_full/retarget_fails.json', 'w') as f:
            json.dump(fails, f, indent=1)
        print(f'failures written to retarget_fails.json ({len(fails)})', flush=True)


if __name__ == '__main__':
    main()

"""AMASS smplx npz -> GMR IK (unitree_g1) -> intermediate qpos cache.

Stage 1 of the amass-core pipeline. Retargets the shared 172-clip Core
manifest (single source of truth: mocap/humanoid21/gmr/build_core.py
clip_list) onto the Unitree G1 29-dof morphology using the upstream
smplx_to_g1.json IK config. Output is a per-clip intermediate npz in
cache/ik/ with raw 30fps kinematics:

    root_pos   (T,3)  world, meters — ground-calibrated (stance sole z=0)
    root_quat  (T,4)  wxyz
    joint_pos  (T,29) radians, mjlab/MJCF order (== GMR xml order)
    fps        scalar, 30
    meta       json string: clip_id/labels/split/src npz/calib dz

Run with the GMR venv:
  mocap/gmr/.venv/bin/python envs/g1/baseline/data/amass/scripts/retarget_core.py [--only SUBSTR]
"""
import argparse, importlib.util, json, pathlib, sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[0]                          # baseline/data/amass
COMBATBENCH = HERE.parents[5]                            # repo root
GMR_ROOT = COMBATBENCH / 'mocap' / 'gmr'
sys.path.insert(0, str(GMR_ROOT))

from general_motion_retargeting import GeneralMotionRetargeting as GMR  # noqa: E402
from general_motion_retargeting.utils.smpl import (  # noqa: E402
    get_smplx_data_offline_fast, load_smplx_file)

def prealign_root(rt, frame):
    """Initialize the root to the frame-0 pelvis target before burn-in.

    Without this, clips whose initial pelvis orientation is far from the
    upright zero pose fail to converge: the feet are anchored in world at
    position cost 100, so the large rotation cannot complete without
    transiently violating the anchors — a least-squares trap with pelvis
    orientation error stuck at ~2.1 rad. The spine3 task then compensates
    by pinning waist_pitch at the BACKWARD limit for the whole clip
    (observed: e12_backfist_right torso arched backward throughout).
    Pre-aligning the free joint collapses frame-0 errors to ~0.1 rad and
    the waist stays near zero. Verified: converges to the same fixed point
    even after 2000 iterations without pre-alignment; converges cleanly
    in ~200 iterations with it.
    """
    rt.update_targets(rt.to_numpy(frame))
    tgt = rt.human_body_to_task1['pelvis'].transform_target_to_world
    q = rt.configuration.q.copy()
    q[0:3] = tgt.translation()
    q[3:7] = tgt.rotation().parameters()
    rt.configuration.update(q)

MOCAP_AMASS = COMBATBENCH / 'mocap' / 'amass'
AMASS_ROOTS = [MOCAP_AMASS / 'smplx_gender_specific',
               MOCAP_AMASS / 'smplx_from_smplh']
SMPLX_FOLDER = GMR_ROOT / 'assets' / 'body_models'
MJLAB_G1_XML = (COMBATBENCH / 'envs' / 'g1' / '.venv' / 'lib' / 'python3.11'
                / 'site-packages' / 'mjlab' / 'asset_zoo' / 'robots'
                / 'unitree_g1' / 'xmls' / 'g1.xml')
TGT_FPS = 30
BURN_IN = 10
CACHE_DIR = DATA_ROOT / 'cache' / 'ik'

FOOT_BODIES = ('left_ankle_roll_link', 'right_ankle_roll_link')


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def clip_list():
    """Shared 172-clip Core manifest from humanoid21 (single source of
    truth). h21's build_core does a bare `import export_phc`, so its gmr
    dir must transiently be on sys.path."""
    h21_gmr = COMBATBENCH / 'mocap' / 'humanoid21' / 'gmr'
    sys.path.insert(0, str(h21_gmr))
    try:
        m = _load_module('h21_build_core', h21_gmr / 'build_core.py')
    finally:
        sys.path.pop(0)
    return m.clip_list()


def find_clip(rel):
    for root in AMASS_ROOTS:
        if (root / rel).exists():
            return root / rel
    raise FileNotFoundError(rel)


# ---------- foot sole geometry (exact capsule lowest point) ----------

class SoleProbe:
    """Exact lowest-point z of the foot collision capsules, per frame.

    Capsule geom: center c (geom_xpos), axis a = geom_xmat[:,2], half
    length h, radius r -> lowest z = min over endpoints (c +/- h*a).z - r.
    """

    def __init__(self, model):
        self.entries = []                    # (geom_id, half_len, radius)
        foot_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
                    for n in FOOT_BODIES}
        for g in range(model.ngeom):
            if model.geom_bodyid[g] in foot_ids and \
                    model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                self.entries.append(
                    (g, float(model.geom_size[g][1]),
                     float(model.geom_size[g][0])))
        self.foot_bids = sorted(foot_ids)

    def sole_z(self, data):
        out = []
        for g, h, r in self.entries:
            c = data.geom_xpos[g]
            a = data.geom_xmat[g].reshape(3, 3)[:, 2]
            z = min(c[2] + h * a[2], c[2] - h * a[2]) - r
            out.append(z)
        return float(min(out))


def ground_calibrate(qpos, mm, dd, probe, fps):
    """Shift root z so median stance sole z == 0 (clip-level offset).

    Stance frames: sole z < 6cm and sole-point speed low. Same contract
    as the humanoid pipelines: IK output carries a systematic few-cm
    sink; lifting root restores z=0-is-floor without touching dof.
    """
    T = len(qpos)
    sole = np.zeros(T)
    foot_xy = np.zeros((T, 2))
    fb = probe.foot_bids
    for t in range(T):
        dd.qpos[:] = qpos[t]
        mujoco.mj_forward(mm, dd)
        sole[t] = probe.sole_z(dd)
        foot_xy[t] = [dd.xpos[fb[0]][2], dd.xpos[fb[1]][2]]
    spd = np.abs(np.gradient(sole, 1.0 / fps))
    stance = (sole < 0.06) & (spd < 1.0)
    if stance.sum() < 5:
        return 0.0
    dz = float(np.clip(-np.median(sole[stance]), -0.12, 0.12))
    return dz


def retarget_one(npz_path):
    smplx_data, body_model, smplx_output, h = load_smplx_file(
        str(npz_path), str(SMPLX_FOLDER))
    frames, fps = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=TGT_FPS)
    rt = GMR(actual_human_height=h, src_human='smplx', tgt_robot='unitree_g1')
    prealign_root(rt, frames[0])
    for _ in range(BURN_IN):
        rt.retarget(frames[0])
    qpos = np.asarray([rt.retarget(f) for f in frames], np.float32)
    return qpos, fps


def export_clip(npz_rel, clip_id, labels, split):
    npz_path = find_clip(npz_rel)
    qpos, fps = retarget_one(npz_path)

    mm = mujoco.MjModel.from_xml_path(str(MJLAB_G1_XML))
    dd = mujoco.MjData(mm)
    probe = SoleProbe(mm)
    dz = ground_calibrate(qpos, mm, dd, probe, fps)
    qpos[:, 2] += dz

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f'{clip_id}.npz'
    meta = {
        'clip_id': clip_id, 'labels': list(labels), 'split': split,
        'src_amass': npz_rel, 'ground_calib_dz': dz,
        'ik_config': 'smplx_to_g1.json (upstream)',
    }
    np.savez(out,
             root_pos=qpos[:, :3].astype(np.float32),
             root_quat=qpos[:, 3:7].astype(np.float32),      # wxyz
             joint_pos=qpos[:, 7:].astype(np.float32),
             fps=np.array([fps], np.int64),
             meta_json=np.array(json.dumps(meta)))
    return clip_id, len(qpos), dz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='substring filter on clip_id')
    args = ap.parse_args()

    clips = clip_list()
    fails, done = [], 0
    for npz_rel, cid, labels, split in clips:
        if args.only and args.only not in cid:
            continue
        try:
            _, T, dz = export_clip(npz_rel, cid, labels, split)
            done += 1
            print(f'[OK] {cid}: T={T} calib_dz={dz:+.4f}', flush=True)
        except Exception as e:
            fails.append((cid, str(e)))
            print(f'[FAIL] {cid}: {e}', flush=True)
    print(f'DONE: {done} exported, {len(fails)} failures', flush=True)
    for cid, err in fails:
        print(f'  FAIL {cid}: {err}')


if __name__ == '__main__':
    main()

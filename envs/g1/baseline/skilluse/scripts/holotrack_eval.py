"""HoloMotion V2 下位控制器直驱跟踪评测:绕过上位拳击策略,参考轨迹直接来自 clip。

与 supermimic tracker 对照同一批 clip 出视频,比较腿法动作质量。
用法:
  python holotrack_eval.py --clip accad_m2ma_kicks_g3_front_kick --out x.mp4
  python holotrack_eval.py --all --outdir ../data/frame_library_amass_rf/videos_holomotion
"""
import argparse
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
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/holoboxing')
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/holoboxing/holomig')
ROOT = Path('/data1/mono/things/combatbench/envs/g1/baseline')
sys.path.insert(0, str(ROOT.parent))

from holomig.chain import (LOWER_ONNX, SCENE_JOINTS, MJLAB_DEFAULT_SCENE, mjlab_action_scale,  # noqa: E402
                   lower_meta, quat_from_matrix_wxyz)
from holomig.fk import G1FK, KEYPOINT_BODIES  # noqa: E402
import onnxruntime as ort  # noqa: E402

HOLOMOTION_ROOT = "/data1/mono/things/combatbench-research/learn/HoloMotion"
if HOLOMOTION_ROOT not in sys.path:
    sys.path.insert(0, HOLOMOTION_ROOT)
from holomotion.src.motion_tracking.link_actor_packing import pack_link_actor_observation  # noqa: E402
from holomotion.src.motion_tracking.link_observation import (  # noqa: E402
    LinkObservationInput, build_link_observation, quat_apply_wxyz,
    quat_conjugate_wxyz, quat_multiply_wxyz)
from holoboxing.evaluation.runtime import reference as hb_reference  # noqa: E402

LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf')
_FRAME_OFFSETS = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
MAX_CONTEXT = 32


def make_env(device, seed=0):
    from mjlab_skill import make_g1_skill_env
    return make_g1_skill_env(num_envs=1, device=device, seed=seed,
                             render_mode='rgb_array', auto_reset=False)


def yaw_of_quat(q):
    """wxyz quat -> yaw (numpy)"""
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_z(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def quat_mul_wxyz(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def rotz_apply(yaw, xyz):
    c, s = np.cos(yaw), np.sin(yaw)
    out = xyz.copy()
    x = xyz[..., 0].copy(); y = xyz[..., 1].copy()
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out


class HoloTracker:
    def __init__(self, device_id=0):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.lower = ort.InferenceSession(LOWER_ONNX, providers=providers)
        self.meta = lower_meta(None, self.lower)
        self.fk = G1FK(n_instances=1)
        self.scale_scene = mjlab_action_scale()
        self.schema = hb_reference.ReferenceSchema()
        self.cache = np.zeros((1, 2, 1, 32, 4, 64), dtype=np.float32)
        self.step_index = 0
        self.last_action = np.zeros(29, dtype=np.float32)

    def reset(self):
        self.cache = np.zeros((1, 2, 1, 32, 4, 64), dtype=np.float32)
        self.step_index = 0
        self.last_action = np.zeros(29, dtype=np.float32)

    def step(self, root_pos, root_quat, jpos_abs, jvel, ang_vel_b, ref_future_pos,
             ref_future_quat, ref_root_pos):
        """ref_future_pos: (5,5,3) world, 5 frames x 5 keypoints; ref_root_pos (3,).

        返回 mjlab raw action (29,) scene order。
        """
        lin_vel_w = np.zeros(3)  # FK 只需要合理速度;跟踪误差项对速度语义不敏感
        kin = self.fk.evaluate(0, root_pos, root_quat, jpos_abs, lin_vel_w, ang_vel_b, jvel)

        root_q = torch.tensor(root_quat, dtype=torch.float32)[None]
        inverse = quat_conjugate_wxyz(root_q)
        actual_position = torch.tensor(kin["link_pos"], dtype=torch.float32)[None]
        actual_quaternion = torch.tensor(kin["link_quat"], dtype=torch.float32)[None]
        local_position = quat_apply_wxyz(inverse[:, None], actual_position - torch.tensor(root_pos, dtype=torch.float32)[None, None])
        local_quaternion = quat_multiply_wxyz(inverse[:, None], actual_quaternion)

        frames, links = 5, 14
        future_position = actual_position[:, None].expand(1, frames, links, 3).clone()
        future_quaternion = actual_quaternion[:, None].expand(1, frames, links, 4).clone()
        future_position[0][:, self.schema.active] = torch.tensor(ref_future_pos, dtype=torch.float32)
        future_quaternion[0][:, self.schema.active] = torch.tensor(ref_future_quat, dtype=torch.float32)
        mask = torch.tensor(
            [name in KEYPOINT_BODIES or name in (
                "pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
                "left_ankle_roll_link", "right_ankle_roll_link")
             for name in hb_reference.COMMAND_LINK_NAMES]
        )
        root_pos_t = torch.tensor(ref_root_pos, dtype=torch.float32)[None]
        command = build_link_observation(
            LinkObservationInput(
                reference_link_pos=future_position,
                reference_link_quat_wxyz=future_quaternion,
                reference_root_pos=root_pos_t,
                reference_root_height=root_pos_t[:, 2:3],
                robot_root_quat_wxyz=root_q,
                robot_link_pos_local=local_position,
                robot_link_quat_local_wxyz=local_quaternion,
                frame_offsets=_FRAME_OFFSETS,
                link_mask=mask,
            ),
            root_link_index=0,
            include_error_terms=True,
        )
        a2m = self.meta["articulation_to_model"]
        jpos_model = torch.tensor(jpos_abs[a2m] - self.meta["default_joint_position"], dtype=torch.float32)[None]
        jvel_model = torch.tensor(jvel[a2m], dtype=torch.float32)[None]
        # grav_b = R^T [0,0,-1]
        rm = quat_conjugate_wxyz(root_q)
        grav_b = quat_apply_wxyz(rm, torch.tensor([[0.0, 0.0, -1.0]]))[0]
        proprioception = torch.cat(
            (
                grav_b[None].float(),
                torch.tensor(ang_vel_b, dtype=torch.float32)[None],
                jpos_model,
                jvel_model,
                torch.tensor(self.last_action)[None],
            ),
            dim=-1,
        )
        lower_obs = pack_link_actor_observation(
            proprioception, command, include_error_terms=True
        ).numpy()
        assert lower_obs.shape == (1, 1378) and np.isfinite(lower_obs).all(), f"bad obs {lower_obs.shape}"

        feed = {
            "obs": lower_obs,
            "past_key_values": self.cache,
            "step_idx": np.asarray([self.step_index], dtype=np.int64),
        }
        values = self.lower.run(["actions", "present_key_values"], feed)
        action = np.asarray(values[0], dtype=np.float32).reshape(29)
        self.cache = np.asarray(values[1]).copy()
        self.step_index += 1
        if self.step_index >= MAX_CONTEXT:
            self.step_index = 0
            self.cache.fill(0.0)
        self.last_action = action.copy()

        target_model = self.meta["default_joint_position"] + self.meta["action_scale"] * action
        target_scene = target_model[self.meta["model_to_articulation"]]
        raw_mjlab = (target_scene - MJLAB_DEFAULT_SCENE) / self.scale_scene
        return raw_mjlab.astype(np.float32)


def track_clip(clip_name, out_path, tracker, device='cuda:0', env=None):
    """跟踪单条 clip 并渲染视频。返回 rootz 统计。"""
    own = env is None
    if own:
        env = make_env(device)
    obs, _ = env.reset()
    tracker.reset()
    ent = env.scene['robot']

    d = _load_npz_validated(LIB / 'clips' / f'{clip_name}.npz')
    body_names = list(d['body_names'])
    kp_idx = [body_names.index(n) for n in KEYPOINT_BODIES]
    pelvis_idx = body_names.index('pelvis')
    nf = d['joint_pos'].shape[0]

    # --- 锚定: clip frame0 root xy/yaw -> 机器人出生 xy/yaw ---
    pos = ent.data.body_link_pos_w[:, 0, :][0].cpu().numpy()
    quat = ent.data.body_link_quat_w[:, 0, :][0].cpu().numpy()
    spawn_xy = pos[:2].copy()
    spawn_yaw = yaw_of_quat(quat)
    clip0_xy = d['body_pos_w'][0, pelvis_idx, :2].copy()
    clip0_yaw = yaw_of_quat(d['body_quat_w'][0, pelvis_idx])
    dyaw = spawn_yaw - clip0_yaw
    qz = quat_z(dyaw)
    # 平移: 旋转后 clip0 xy 对齐 spawn
    rot0 = rotz_apply(dyaw, clip0_xy)
    offset_xy = spawn_xy - rot0

    def xform_pos(p):  # (...,3) clip世界 -> 仿真世界
        out = rotz_apply(dyaw, p)
        out[..., :2] += offset_xy
        return out

    def xform_quat(q):  # (...,4) wxyz
        flat = q.reshape(-1, 4)
        out = np.stack([quat_mul_wxyz(qz, x) for x in flat], 0)
        return out.reshape(q.shape)

    # 预变换全部关键点和根轨迹
    kp_pos_all = xform_pos(d['body_pos_w'][:, kp_idx, :])    # (nf,5,3)
    kp_quat_all = xform_quat(d['body_quat_w'][:, kp_idx, :])  # (nf,5,4)
    root_pos_all = xform_pos(d['body_pos_w'][:, pelvis_idx, :])  # (nf,3)

    import imageio.v2 as imageio
    writer = imageio.get_writer(out_path, fps=25, codec='libx264', quality=8)
    rootz = []
    fell = False
    for t in range(nf):
        # 真状态
        pos = ent.data.body_link_pos_w[:, 0, :][0].cpu().numpy()
        quat = ent.data.body_link_quat_w[:, 0, :][0].cpu().numpy()
        jp = ent.data.joint_pos[0].cpu().numpy()
        jv = ent.data.joint_vel[0].cpu().numpy()
        # body-local ang vel: R^T @ world
        avw = ent.data.body_link_ang_vel_w[:, 0, :][0].cpu().numpy() if hasattr(ent.data, 'body_link_ang_vel_w') else ent.data.root_ang_vel_w[0].cpu().numpy()
        rmat = np.array(quat).reshape(4)
        # 用 FK 前的旋转: 简化—以 quat 转旋转矩阵
        from holomig.chain import rot_matrix_wxyz
        R = rot_matrix_wxyz(rmat)
        avb = R.T @ avw

        # 参考: 未来 t+1..t+5(clip end clamp)
        idx = np.minimum(t + np.array([1, 2, 3, 4, 5]), nf - 1)
        ref_pos = kp_pos_all[idx]    # (5,5,3)
        ref_quat = kp_quat_all[idx]  # (5,5,4)
        # root ref: 当前时刻 clip 参考骨盆位置(含 xy!——语义是参考系锚点,不是机器人位置)
        rp = root_pos_all[min(t, nf - 1)].copy()

        raw = tracker.step(pos, quat, jp, jv, avb, ref_pos, ref_quat, rp)
        act = torch.tensor(raw, dtype=torch.float32, device=device)[None]
        obs, rew, term, tout, extras = env.step(act)
        if bool(term.item()):
            fell = True
        rootz.append(float(pos[2]))
        if t % 2 == 0:
            frame = env.render()
            if frame is not None:
                writer.append_data(frame)
    writer.close()
    if own:
        env.close()
    return {'frames': nf, 'fell': fell, 'rootz_min': min(rootz), 'rootz_final': rootz[-1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--clip', default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--all', action='store_true')
    p.add_argument('--outdir', default=None)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    tracker = HoloTracker()
    if args.all:
        outdir = Path(args.outdir or LIB / 'videos_holomotion')
        outdir.mkdir(parents=True, exist_ok=True)
        meta = json.load(open(LIB / 'clips_meta.json'))
        results = []
        env = make_env(args.device)
        for m in meta:
            cn = m['name']
            print(f'=== {cn}', flush=True)
            r = track_clip(cn, str(outdir / f'{cn}_track.mp4'), tracker, args.device, env=env)
            results.append({'clip': cn, **r})
            print(f"   track: fell={r['fell']} rootz_min={r['rootz_min']:.2f} final={r['rootz_final']:.2f}", flush=True)
        json.dump(results, open(outdir / 'track_report.json', 'w'), indent=1)
        print('all done ->', outdir)
    else:
        r = track_clip(args.clip, args.out, tracker, args.device)
        print('track video:', args.out, r)


if __name__ == '__main__':
    main()

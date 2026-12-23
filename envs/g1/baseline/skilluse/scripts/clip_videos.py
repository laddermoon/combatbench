"""v4 clip 视频工具(G1 mjlab skill env)。

ref:   运动学回放参考 clip(写状态+forward,无物理)
track: 冻结 dense tracker 闭环跟踪 clip,物理仿真

用法:
  python clip_videos.py ref   --clip kangning-001_seg0 --out ref.mp4
  python clip_videos.py track --clip kangning-001_seg0 --out track.mp4
  python clip_videos.py all --outdir ../outputs/v4_clips   # 全部 clip 两种视频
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
from graph_harness import (MotionGraphLibrary, anchor_ori_feature, yaw_of_quat_torch,  # noqa: E402
                           TRACKED_BODIES, ANCHOR_IDX, FUTURE, HIST, OBS_DIM, SM, ROOT)  # noqa: E402

V4 = ROOT / 'skilluse/data/frame_library_v4'
LIBDIR = V4  # 可由 --lib 覆盖
sys.path.insert(0, str(ROOT.parent))  # envs/g1


def build_manifest():
    """v4 clips 已含 +9 padding,manifest 直接列文件。"""
    man_dir = LIBDIR / 'padded_clips'
    man_dir.mkdir(parents=True, exist_ok=True)
    man_path = man_dir / 'manifest.json'
    if man_path.exists():
        return man_path
    clips = []
    for f in sorted((LIBDIR / 'clips').glob('*.npz')):
        d = _load_npz_validated(f)
        # 复制到 padded_clips 目录(manifest 相对路径解析)
        dst = man_dir / f.name
        if not dst.exists():
            np.savez(dst, **{k: d[k] for k in d})
        clips.append({'file': f.name, 'frames': int(d['joint_pos'].shape[0])})
    json.dump({'schema_version': 1, 'fps': 50, 'quaternion_order': 'wxyz', 'clips': clips},
              open(man_path, 'w'), indent=1)
    return man_path


def make_env(device, seed=0):
    from mjlab_skill import make_g1_skill_env
    return make_g1_skill_env(num_envs=1, device=device, seed=seed,
                             render_mode='rgb_array', auto_reset=False)


def clip_index(man_path, clip_name):
    man = json.load(open(man_path))
    names = [c['file'].replace('.npz', '') for c in man['clips']]
    return names.index(clip_name)


def render_ref(clip_name, out_path, device='cuda:0', stride=1, env=None):
    """运动学回放:逐帧写 root pose + joint pos,forward 后渲染。"""
    own = env is None
    if own:
        env = make_env(device)
        env.reset()
    d = _load_npz_validated(LIBDIR / 'clips' / f'{clip_name}.npz')
    ent = env.scene['robot']
    import imageio.v2 as imageio
    writer = imageio.get_writer(out_path, fps=int(50 / stride), codec='libx264', quality=8)
    nf = d['joint_pos'].shape[0]
    for t in range(0, nf, stride):
        pose = torch.zeros(1, 7, device=device)
        pose[0, 0:3] = torch.as_tensor(d['body_pos_w'][t, 0], device=device, dtype=torch.float32)
        pose[0, 3:7] = torch.as_tensor(d['body_quat_w'][t, 0], device=device, dtype=torch.float32)
        joints = torch.as_tensor(d['joint_pos'][t][None, :], device=device, dtype=torch.float32)
        ent.data.write_root_pose(pose)
        ent.data.write_root_velocity(torch.zeros(1, 6, device=device))
        ent.data.write_joint_position(joints)
        ent.data.write_joint_velocity(torch.zeros_like(joints))
        env.sim.forward()
        frame = env.render()
        if frame is not None:
            writer.append_data(frame)
    writer.close()
    if own:
        env.close()
    return nf


def render_track(clip_name, out_path, device='cuda:0', stride=1, checkpoint=None, env=None):
    """tracker 闭环跟踪:锚定到 spawn,顺播到底。"""
    sys.path.insert(0, str(SM / 'scripts'))
    from eval_cpose import load_actor, make_policy
    from sm_port.metadata import robot_metadata
    from sm_port.patches import apply_patches
    import src.tasks.supermimic.models.kinematics as sm_kinematics
    apply_patches(proprio97=True, env='cb')
    sm_kinematics.robot_metadata = robot_metadata

    checkpoint = checkpoint or SM / 'runs/full86_warmstart/policy_best.pt'
    actor, _ = load_actor(checkpoint, device)
    policy = make_policy(actor, 'dense')

    man_path = build_manifest()
    glib = MotionGraphLibrary(man_path, 1, device)
    mi = clip_index(man_path, clip_name)
    nframes = json.load(open(man_path))['clips'][mi]['frames']

    own = env is None
    if own:
        env = make_env(device)
    obs, _ = env.reset()
    ent = env.scene['robot']

    # 锚定到 spawn:frame 0 对齐机器人当前 xy/yaw
    pos = ent.data.body_link_pos_w[:, 0, :]
    quat = ent.data.body_link_quat_w[:, 0, :]
    xy, yaw = pos[:, :2], yaw_of_quat_torch(quat)
    ids = torch.zeros(1, dtype=torch.long, device=device)
    glib.anchor_at_jump(ids, 0, torch.full((1,), mi, device=device), torch.zeros(1, dtype=torch.long, device=device), xy, yaw)
    motion_id = torch.full((1,), mi, dtype=torch.long, device=device)

    torso_idx = ent.body_names.index('torso_link')

    def make_obs103(frame_id):
        ref = glib.get_frame(motion_id, torch.full((1,), frame_id, dtype=torch.long, device=device), 0)
        torso_q = ent.data.body_link_quat_w[:, torso_idx, :]
        ori6 = anchor_ori_feature(torso_q, ref['body_quat_w'][:, ANCHOR_IDX, :])
        return torch.cat((obs['actor'][:, :97], ori6), dim=-1)

    history = torch.zeros(1, HIST, OBS_DIM, device=device)
    h0 = make_obs103(0)
    history[:] = h0[:, None, :].expand(-1, HIST, -1).clone()

    import imageio.v2 as imageio
    writer = imageio.get_writer(out_path, fps=int(50 / stride), codec='libx264', quality=8)
    rootz = []
    fell = False
    maxlen = nframes - 1
    fid = 0
    for t in range(nframes):
        ref = glib.get_future(motion_id, torch.full((1,), fid, dtype=torch.long, device=device), 0)
        with torch.no_grad():
            action = policy(history, ref)
        obs, rew, term, tout, extras = env.step(action)
        fid = min(fid + 1, maxlen)
        cur = make_obs103(fid)
        history = torch.roll(history, -1, dims=1)
        history[:, -1] = cur
        rootz.append(ent.data.body_link_pos_w[0, 0, 2].item())
        if term.item():
            fell = True
        if t % stride == 0:
            frame = env.render()
            if frame is not None:
                writer.append_data(frame)
    writer.close()
    if own:
        env.close()
    return {'frames': nframes, 'fell': fell, 'rootz_min': min(rootz), 'rootz_final': rootz[-1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['ref', 'track', 'all'])
    p.add_argument('--clip', default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--outdir', default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--lib', default='v4', choices=['v4', 'amass_rf'])
    p.add_argument('--checkpoint', default=None)
    args = p.parse_args()

    global LIBDIR
    if args.lib == 'amass_rf':
        LIBDIR = ROOT / 'skilluse/data/frame_library_amass_rf'
    if args.mode == 'all':
        outdir = Path(args.outdir or LIBDIR / 'videos')
        outdir.mkdir(parents=True, exist_ok=True)
        meta = json.load(open(LIBDIR / 'clips_meta.json'))
        results = []
        env_ref = make_env(args.device)
        env_ref.reset()
        env_track = make_env(args.device)
        for m in meta:
            cn = m['name']
            print('=== %s' % cn, flush=True)
            render_ref(cn, str(outdir / f'{cn}_ref.mp4'), args.device, env=env_ref)
            r = render_track(cn, str(outdir / f'{cn}_track.mp4'), args.device, checkpoint=args.checkpoint, env=env_track)
            results.append({'clip': cn, **r})
            print('   track: fell=%s rootz_min=%.2f final=%.2f' % (r['fell'], r['rootz_min'], r['rootz_final']), flush=True)
        json.dump(results, open(outdir / 'track_report.json', 'w'), indent=1)
        print('all done ->', outdir)
    elif args.mode == 'ref':
        n = render_ref(args.clip, args.out, args.device)
        print('ref video:', args.out, n, 'frames')
    else:
        r = render_track(args.clip, args.out, args.device)
        print('track video:', args.out, r)


if __name__ == '__main__':
    main()

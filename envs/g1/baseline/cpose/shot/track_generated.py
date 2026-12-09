"""Decisive experiment: can the student tracker follow diffusion-generated CPose trajectories?

Protocol:
  - N generated samples + N real-segment controls rolled in ONE batch
  - init: for generated samples, nearest real-segment frame-0 (pose15+tilt+z descriptor)
    provides the dense reset state; controls use their own true frame
  - instructions: rolling 5-frame windows re-anchored in pure CPose space
    (no dense reference involved - exactly the deployment pathway)
  - metrics: survival (termination), z tracking error, xy divergence vs instruction
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import torch
import torch.nn as nn

_spec = importlib.util.spec_from_file_location(
    "cpose_v2", "/data1/mono/things/combatbench/envs/g1/baseline/cpose/cpose_v2.py")
_cpose = importlib.util.module_from_spec(_spec)
sys.modules["cpose_v2"] = _cpose
_spec.loader.exec_module(_cpose)

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY  # noqa: E402
from unisupermimic.contracts.geometry import mat_to_quat, matvec  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.evaluate import make_eval_env  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.mdp import MAX_STEP_REWARD  # noqa: E402

SEG_LEN, HORIZON = 50, 46   # segment frames; rollout steps (windows t..t+5 need 51 -> use 45)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def segment_to_windows(seg: torch.Tensor) -> torch.Tensor:
    """seg (S,50,22) self-anchored cpose frames -> (S,45,110) rolling windows.

    window t covers segment frames t+1..t+5 re-anchored to frame t. xy/yaw are
    re-anchored in CPose space (exact transform); z/tilt/pose copied per frame.
    """
    S, T, C = seg.shape
    xy = seg[..., 0:2]                       # position in segment frame (anchor at origin)
    z = seg[..., 2:3]
    tilt = seg[..., 3:6]
    yaw = seg[..., 6:7]                      # yaw relative to segment anchor
    pose = seg[..., 7:]
    wins = []
    yw = yaw.squeeze(-1)                                          # (S,T)
    for t in range(HORIZON - 1):
        fr = slice(t + 1, t + 6)
        ay = yw[:, t]                                             # (S,)
        ca, sa = torch.cos(-ay)[:, None], torch.sin(-ay)[:, None]  # (S,1)
        dxy = xy[:, fr] - xy[:, t][:, None, :]                    # (S,5,2)
        x = dxy[..., 0] * ca - dxy[..., 1] * sa                   # (S,5)
        y = dxy[..., 0] * sa + dxy[..., 1] * ca                   # (S,5)
        xy_w = torch.stack([x, y], -1)                            # (S,5,2)
        yaw_w = wrap(yw[:, fr] - yw[:, t][:, None]).unsqueeze(-1)  # (S,5,1)
        frame_feats = torch.cat([xy_w, z[:, fr], tilt[:, fr], yaw_w, pose[:, fr]], -1)  # (S,5,22)
        wins.append(frame_feats.reshape(S, 5 * 22))
    return torch.stack(wins, 1)                                   # (S,45,110)


class StudentMLP(nn.Module):
    def __init__(self, hidden, in_dim, out_dim):
        super().__init__()
        layers, prev = [], in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ELU()]
            prev = width
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


def proprio97(record, mdp, a_prev):
    state = mdp.codec.unflatten(record["s"])
    pos, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    rt = rotation.transpose(-1, -2)
    return torch.cat(
        (matvec(rt, lin_vel), matvec(rt, ang_vel), -rotation[..., 2, :],
         joint_pos - mdp.default_q, joint_vel, a_prev, pos[..., 2:3]), -1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--samples", type=Path, default=Path('/data1/dev/shot_ws/samples_v1.pt'))
    parser.add_argument("--n", type=int, default=256)
    args = parser.parse_args()

    device = torch.device('cuda')
    # ---- load generated samples and real segment cache
    gen = torch.load(args.samples, map_location='cpu', weights_only=False)['samples'].float()[: args.n]
    segdata = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
    real_all = segdata['segments'].float()
    rsel = torch.randperm(real_all.shape[0])[: args.n]
    real = real_all[rsel]

    # ---- match generated samples to nearest real frame-0 states (descriptor: z,tilt,pose15)
    def frame0_desc(x):
        return torch.cat([x[:, 0, 2:3], x[:, 0, 3:6], x[:, 0, 7:]], -1)  # (S,19)
    dg = frame0_desc(gen).to(device)
    dr_all = frame0_desc(real_all).to(device)
    match_idx = torch.zeros(gen.shape[0], dtype=torch.long)
    for i in range(0, gen.shape[0], 64):
        d = torch.cdist(dg[i:i+64], dr_all)
        match_idx[i:i+64] = d.argmin(dim=1).cpu()

    # ---- map real segment index -> (clip position in library order, frame) for reset
    # segments cache order == clip_names order, stride 25, segment k starts at frame 25k
    starts, nseg, names = segdata['clip_starts'], segdata['clip_nseg'], segdata['clip_names']
    seg2clip = torch.zeros(real_all.shape[0], dtype=torch.long)
    seg2frame = torch.zeros(real_all.shape[0], dtype=torch.long)
    for ci in range(len(names)):
        s0 = int(starts[ci]); cnt = int(nseg[ci])
        seg2clip[s0:s0+cnt] = ci
        seg2frame[s0:s0+cnt] = torch.arange(cnt) * 25

    # ---- build instruction windows for both groups
    win_gen = segment_to_windows(gen)      # (n,45,110)
    win_real = segment_to_windows(real)    # (n,45,110)
    windows = torch.cat([win_gen, win_real], 0).to(device)   # (2n,45,110)

    # ---- set up env, reset rows: generated rows init at matched real frames; controls at own
    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=2 * args.n, default_num_envs=16384)
    device = torch.device(env.device)
    mdp = env.supermimic_mdp
    motion = mdp.motion
    windows = windows.to(device)

    blob = torch.load(args.student, map_location=device, weights_only=True)
    model = StudentMLP(tuple(blob["hidden"]), blob["in_dim"], blob["out_dim"]).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    x_mean, x_std = blob["x_mean"].to(device), blob["x_std"].to(device)

    # map cache clip index -> library clip index (names must align with motion.names)
    name2lib = {n: i for i, n in enumerate(motion.names)}
    n = args.n
    reset_frames = torch.zeros(2 * n, dtype=torch.long)
    for row in range(2 * n):
        if row < n:
            seg_i = int(match_idx[row])
        else:
            seg_i = int(rsel[row - n])
        ci = int(seg2clip[seg_i]); fr = int(seg2frame[seg_i])
        lib = name2lib.get(names[ci])
        if lib is None:
            raise RuntimeError(f'clip name {names[ci]} not in motion library')
        lib_start = int(motion.clip_start[lib].item())
        reset_frames[row] = lib_start + fr
    _, reset_info = env.reset_to_frames(reset_frames.to(device))
    current = reset_info[STATE_KEY]
    a_prev = torch.zeros(env.num_envs, mdp.codec.action_dim, device=device)

    # ---- rollout HORIZON-1 steps; measure pelvis z / xy and termination
    segz = torch.cat([gen[:, :, 2], real[:, :, 2]], 0).to(device)
    term = torch.zeros(2 * n, dtype=torch.bool, device=device)
    z_err_sum = torch.zeros(2 * n, device=device)
    z_cnt = torch.zeros(2 * n, device=device)
    xy_final = torch.zeros(2 * n, 2, device=device)
    pos0 = None
    yaw0 = torch.zeros(2 * n, device=device)
    t0 = time.time()
    for step in range(HORIZON - 1):
        prop = proprio97(current, mdp, a_prev)
        x = torch.cat([prop, windows[:, step]], -1)
        action = model((x - x_mean) / x_std)
        state = env.step(action)
        transition = state.info[TRANSITION_KEY]
        term |= transition["term"]
        st = mdp.codec.unflatten(state.info[STATE_KEY]["s"])
        pos, rotm = st[0], st[1]
        if pos0 is None:
            pos0 = pos[:, :2].clone()
            yaw0 = torch.atan2(rotm[:, 1, 0], rotm[:, 0, 0])
        # instructed z at this step: window frame min(step+1, ...) z channel (col 2 of frame j)
        alive = ~term
        z_inst = segz[:, step + 1]
        z_err = (pos[:, 2] - z_inst).abs()
        z_err_sum += torch.where(alive, z_err, torch.zeros_like(z_err))
        z_cnt += alive.float()
        xy_final = pos[:, :2] - pos0
        current = state.info[STATE_KEY]
        a_prev = action.detach().clone()

    # xy instruction total displacement over segment: frame HORIZON xy - frame0 xy
    gen_xy_inst = (gen[:, HORIZON - 1, 0:2] - gen[:, 0, 0:2]).to(device)
    real_xy_inst = (real[:, HORIZON - 1, 0:2] - real[:, 0, 0:2]).to(device)
    xy_inst = torch.cat([gen_xy_inst, real_xy_inst], 0)
    # rotate world displacement into the robot's initial ego frame for comparison
    ca, sa = torch.cos(-yaw0), torch.sin(-yaw0)
    rx = xy_final[:, 0] * ca - xy_final[:, 1] * sa
    ry = xy_final[:, 0] * sa + xy_final[:, 1] * ca
    xy_ego = torch.stack([rx, ry], -1)
    xy_err = (xy_ego - xy_inst).norm(dim=-1)

    out = {
        'generated': {
            'survival': 1 - term[:n].float().mean().item(),
            'z_err_mean': (z_err_sum[:n] / z_cnt[:n].clamp_min(1)).mean().item(),
            'xy_err_mean': xy_err[:n].mean().item(),
        },
        'control_real': {
            'survival': 1 - term[n:].float().mean().item(),
            'z_err_mean': (z_err_sum[n:] / z_cnt[n:].clamp_min(1)).mean().item(),
            'xy_err_mean': xy_err[n:].mean().item(),
        },
        'seconds': time.time() - t0,
    }
    print(json.dumps(out, indent=1))
    Path('/data1/dev/shot_ws/track_gen_result.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

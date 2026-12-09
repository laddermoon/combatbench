"""Persistent labeling service: watches a job directory, labels segment files as they appear.

Job protocol: drop `<name>.input.pt` ({"segments": (N,50,22)}) into the jobs dir;
service writes `<name>.labeled.pt` ({"labels": (N,4)}) and removes the input.
Env created once, amortized across all jobs.
"""
import sys, time
from pathlib import Path
import torch

sys.argv = [sys.argv[0]] + sys.argv[1:]
# reuse label_rollouts as a library by exec'ing its functions — simplest: subprocess-free copy
import importlib.util, math, argparse

_spec = importlib.util.spec_from_file_location(
    "cpose_v2", "/data1/mono/things/combatbench/envs/g1/baseline/cpose/cpose_v2.py")
_cpose = importlib.util.module_from_spec(_spec)
sys.modules["cpose_v2"] = _cpose
_spec.loader.exec_module(_cpose)

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY  # noqa: E402
from unisupermimic.contracts.geometry import matvec  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.evaluate import make_eval_env  # noqa: E402
import torch.nn as nn

HORIZON = 46

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def segment_to_windows(seg):
    S, T, C = seg.shape
    xy = seg[..., 0:2]; z = seg[..., 2:3]; tilt = seg[..., 3:6]
    yaw = seg[..., 6:7]; pose = seg[..., 7:]
    yw = yaw.squeeze(-1)
    wins = []
    for t in range(HORIZON - 1):
        fr = slice(t + 1, t + 6)
        ay = yw[:, t]
        ca, sa = torch.cos(-ay)[:, None], torch.sin(-ay)[:, None]
        dxy = xy[:, fr] - xy[:, t][:, None, :]
        x = dxy[..., 0] * ca - dxy[..., 1] * sa
        y = dxy[..., 0] * sa + dxy[..., 1] * ca
        xy_w = torch.stack([x, y], -1)
        yaw_w = wrap(yw[:, fr] - yw[:, t][:, None]).unsqueeze(-1)
        feats = torch.cat([xy_w, z[:, fr], tilt[:, fr], yaw_w, pose[:, fr]], -1)
        wins.append(feats.reshape(S, 5 * 22))
    return torch.stack(wins, 1)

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1024)
    args = parser.parse_args()
    args.jobs.mkdir(parents=True, exist_ok=True)

    print('service: loading env...', flush=True)
    segdata = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
    real_all = segdata['segments'].float()
    starts, nseg, names = segdata['clip_starts'], segdata['clip_nseg'], segdata['clip_names']
    seg2clip = torch.zeros(real_all.shape[0], dtype=torch.long)
    seg2frame = torch.zeros(real_all.shape[0], dtype=torch.long)
    for ci in range(len(names)):
        s0 = int(starts[ci]); cnt = int(nseg[ci])
        seg2clip[s0:s0+cnt] = ci
        seg2frame[s0:s0+cnt] = torch.arange(cnt) * 25

    device0 = torch.device('cuda')
    def frame0_desc(x):
        return torch.cat([x[:, 0, 2:3], x[:, 0, 3:6], x[:, 0, 7:]], -1)
    dr_all = frame0_desc(real_all).to(device0)

    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=args.batch, default_num_envs=16384)
    device = torch.device(env.device)
    mdp = env.supermimic_mdp
    motion = mdp.motion
    blob = torch.load(args.student, map_location=device, weights_only=True)
    model = StudentMLP(tuple(blob["hidden"]), blob["in_dim"], blob["out_dim"]).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    x_mean, x_std = blob["x_mean"].to(device), blob["x_std"].to(device)
    name2lib = {n: i for i, n in enumerate(motion.names)}
    print('service: ready, watching', args.jobs, flush=True)

    @torch.inference_mode()
    def label_batch(segs):
        N = segs.shape[0]
        labels = torch.zeros(N, 4)
        for b0 in range(0, N, args.batch):
            batch = segs[b0:b0 + args.batch]
            B = batch.shape[0]
            if B < args.batch:
                pad = batch[:1].repeat(args.batch - B, 1, 1)
                batch = torch.cat([batch, pad], 0)
            dg = frame0_desc(batch).to(device)  # batch is full-width padded
            BW = batch.shape[0]
            match_idx = torch.zeros(BW, dtype=torch.long)
            for i in range(0, BW, 128):
                d = torch.cdist(dg[i:i+128], dr_all)
                match_idx[i:i+128] = d.argmin(dim=1).cpu()
            reset_frames = torch.zeros(BW, dtype=torch.long)
            for row in range(BW):
                seg_i = int(match_idx[row])
                ci = int(seg2clip[seg_i]); fr = int(seg2frame[seg_i])
                lib = name2lib.get(names[ci])
                lib_start = int(motion.clip_start[lib].item())
                reset_frames[row] = lib_start + fr
            env_ids = torch.arange(BW, device=device)
            _, reset_info = env.reset_to_frames(reset_frames.to(device), env_ids=env_ids)
            current = reset_info[STATE_KEY]
            a_prev = torch.zeros(env.num_envs, mdp.codec.action_dim, device=device)
            windows = segment_to_windows(batch).to(device)
            segz = batch[:, :, 2].to(device)
            term = torch.zeros(BW, dtype=torch.bool, device=device)
            z_err_sum = torch.zeros(BW, device=device)
            z_cnt = torch.zeros(BW, device=device)
            pos0 = None
            yaw0 = torch.zeros(BW, device=device)
            xy_final = torch.zeros(BW, 2, device=device)
            alive_steps = torch.zeros(BW, device=device)
            for step in range(HORIZON - 1):
                prop = proprio97(current, mdp, a_prev)
                x = torch.cat([prop, windows[:, step]], -1)
                action = model((x - x_mean) / x_std)
                state = env.step(action)
                transition = state.info[TRANSITION_KEY]
                term |= transition["term"][:BW]
                st = mdp.codec.unflatten(state.info[STATE_KEY]["s"])
                pos, rotm = st[0][:BW], st[1][:BW]
                if pos0 is None:
                    pos0 = pos[:, :2].clone()
                    yaw0 = torch.atan2(rotm[:, 1, 0], rotm[:, 0, 0])
                alive = ~term
                z_err = (pos[:, 2] - segz[:, step + 1]).abs()
                z_err_sum += torch.where(alive, z_err, torch.zeros_like(z_err))
                z_cnt += alive.float()
                alive_steps += alive.float()
                xy_final = pos[:, :2] - pos0
                current = state.info[STATE_KEY]
                a_prev = action.detach().clone()
            xy_inst = (batch[:, HORIZON - 1, 0:2] - batch[:, 0, 0:2]).to(device)
            ca, sa = torch.cos(-yaw0), torch.sin(-yaw0)
            rx = xy_final[:, 0] * ca - xy_final[:, 1] * sa
            ry = xy_final[:, 0] * sa + xy_final[:, 1] * ca
            xy_err = (torch.stack([rx, ry], -1) - xy_inst).norm(dim=-1)
            z_err_mean = z_err_sum / z_cnt.clamp_min(1)
            labels[b0:b0+B, 0] = term[:B].float().cpu()
            labels[b0:b0+B, 1] = z_err_mean[:B].cpu()
            labels[b0:b0+B, 2] = xy_err[:B].cpu()
            labels[b0:b0+B, 3] = (alive_steps[:B] / (HORIZON - 1)).cpu()
        return labels

    seen = set()
    while True:
        for f in sorted(args.jobs.glob('*.input.pt')):
            if f in seen:
                continue
            try:
                segs = torch.load(f, map_location='cpu', weights_only=False)['segments'].float()
            except Exception:
                continue  # partial write; retry next tick
            t0 = time.time()
            labels = label_batch(segs)
            out = f.with_suffix('').with_suffix('.labeled.pt')
            torch.save({'labels': labels}, out)
            f.unlink()
            seen.add(f)
            print(f'labeled {f.stem}: N={segs.shape[0]} term {labels[:,0].mean():.2f} '
                  f'z {labels[:,1].mean():.3f} in {time.time()-t0:.0f}s', flush=True)
        time.sleep(1.0)


if __name__ == '__main__':
    main()

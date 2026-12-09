"""Noise-thickness probe: how far off the CPose manifold can the student tracker tolerate?

Injects calibrated noise into the cpose110 instruction stream of real clips and
measures tracking degradation. Noise scale = sigma * per-channel std of the
50-frame segment cache (physical units). Two temporal variants:
  iid    - independent per frame (worst-case jitter)
  smooth - moving-average filtered (closer to diffusion-sample error structure)

Temporally consistent: noise is generated per clip-frame once at clip assignment,
so overlapping windows see consistent corruption.

Usage:
  cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
  CUDA_VISIBLE_DEVICES=5 uv run --no-sync python ../noise_probe.py \
      --run_dir runs/amass_full_001 --student ../dagger_runs/v3_big_holdout/student_r11.pt
"""
from __future__ import annotations

import argparse, importlib.util, json, sys, time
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

SUPERMIMIC_TRACKED_BODY_NAMES = _cpose.SUPERMIMIC_TRACKED_BODY_NAMES
cpose_encode_clip = _cpose.cpose_encode_clip
flatten_cpose_clip = _cpose.flatten_cpose_clip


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


def student_inputs(record, mdp, motion, a_prev, noise_state):
    state = mdp.codec.unflatten(record["s"])
    pos, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    rt = rotation.transpose(-1, -2)
    proprio = torch.cat(
        (matvec(rt, lin_vel), matvec(rt, ang_vel), -rotation[..., 2, :],
         joint_pos - mdp.default_q, joint_vel, a_prev, pos[..., 2:3]), -1)
    frames = record["f"]
    fut = motion.future_frames(frames, 5)
    bs = motion.body_state(fut.reshape(-1))
    body_q = mat_to_quat(bs[1].reshape(*fut.shape, -1, 3, 3))
    ref_state = motion.ref_state(frames)
    anchor_R = ref_state[1]
    anchor_xy = ref_state[0][..., :2]
    anchor_yaw = torch.atan2(anchor_R[..., 1, 0], anchor_R[..., 0, 0])
    clip = cpose_encode_clip(
        {"body_pos_w": bs[0].reshape(*fut.shape, -1, 3), "body_quat_w": body_q},
        anchor_xy, anchor_yaw, body_names=SUPERMIMIC_TRACKED_BODY_NAMES)
    flat = flatten_cpose_clip(clip)                      # (E, 5*22)
    if noise_state is not None:
        noise_pad, chan_scale, clip_start_of_env = noise_state
        E = frames.shape[0]
        win = flat.reshape(E, 5, 22)
        maxlen = noise_pad.shape[1]
        arange_e = torch.arange(E, device=flat.device)
        for j in range(5):
            loc = (frames + 1 + j - clip_start_of_env).clamp(0, maxlen - 1)
            nb = noise_pad[arange_e, loc]              # (E,22)
            win[:, j, :] += nb * chan_scale
        flat = win.reshape(E, 5 * 22)
    return torch.cat((proprio, flat), dim=-1)


def make_noise(length, variant, device):
    n = torch.randn(length + 12, 22, device=device)
    if variant == 'smooth':
        k = 9
        pad = k // 2
        xp = torch.cat([n[:1].repeat(pad, 1), n, n[-1:].repeat(pad, 1)], 0)
        ker = torch.ones(22, 1, k, device=device) / k
        ns = torch.nn.functional.conv1d(xp.T.unsqueeze(0).reshape(1, 22, -1), ker, groups=22).reshape(22, -1).T
        n = ns / ns.std(dim=0, keepdim=True).clamp_min(1e-6) * n.std()
    return n


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--num-clips", type=int, default=768)
    parser.add_argument("--variant", type=str, default='iid')
    parser.add_argument("--sigmas", type=str, default='0,0.1,0.2,0.35,0.5,0.8')
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=args.num_clips, default_num_envs=16384)
    device = torch.device(env.device)
    mdp = env.supermimic_mdp
    motion = mdp.motion

    blob = torch.load(args.student, map_location=device, weights_only=True)
    model = StudentMLP(tuple(blob["hidden"]), blob["in_dim"], blob["out_dim"]).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    x_mean, x_std = blob["x_mean"].to(device), blob["x_std"].to(device)

    seg = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
    chan_std = seg['std'].to(device)                     # (22,)

    total = len(motion.names)
    order_all = motion.clip_len.argsort(descending=True, stable=True)
    stride = max(1, total // args.num_clips)
    clip_order = order_all[::stride][:args.num_clips]
    num_clips = len(clip_order)
    print(f'probing {num_clips} clips, variant={args.variant}', flush=True)

    results = {}
    for sigma in [float(s) for s in args.sigmas.split(',')]:
        ordered_starts = motion.clip_start[clip_order].clone()
        _, reset_info = env.reset_to_frames(ordered_starts.clone())
        current = reset_info[STATE_KEY]
        a_prev = torch.zeros(env.num_envs, mdp.codec.action_dim, device=device)
        assigned = clip_order[: env.num_envs].to(device).clone()

        lens = motion.clip_len[assigned]
        maxlen = int(lens.max().item()) + 16
        noise_pad = torch.zeros(env.num_envs, maxlen, 22, device=device)
        for i in range(env.num_envs):
            L = int(lens[i].item()) + 8
            noise_pad[i, :L] = make_noise(L, args.variant, device)[:L] * sigma
        clip_start_of_env = motion.clip_start[assigned].clone()

        returns = torch.zeros(total, device=device)
        failed = torch.zeros(total, dtype=torch.bool, device=device)
        steps = torch.zeros(total, dtype=torch.int64, device=device)
        t0 = time.time()
        while bool((assigned >= 0).any()):
            x = student_inputs(current, mdp, motion, a_prev,
                               (noise_pad, chan_std, clip_start_of_env) if sigma > 0 else None)
            action = model((x - x_mean) / x_std)
            state = env.step(action)
            transition = state.info[TRANSITION_KEY]
            active = assigned >= 0
            active_ids = active.nonzero(as_tuple=False).flatten()
            ac = assigned[active_ids]
            returns[ac] += transition["r"][active_ids]
            steps[ac] += 1
            failed[ac] |= transition["term"][active_ids]
            current = state.info[STATE_KEY]
            a_prev = torch.where(active[:, None], action, torch.zeros_like(action)).detach().clone()
            completed = (transition["done"] & active).nonzero(as_tuple=False).flatten()
            assigned[completed] = -1

        rolled = clip_order.clone()
        maxr = (motion.clip_len - 1).float() * MAX_STEP_REWARD
        nr = returns[rolled] / maxr[rolled]
        row = {
            'sigma': sigma,
            'norm_return': nr.mean().item(),
            'median': nr.median().item(),
            'frac_below_0.5': (nr < 0.5).float().mean().item(),
            'n_failed_term': int(failed[rolled].sum().item()),
            'seconds': time.time() - t0,
        }
        results[str(sigma)] = row
        print(json.dumps(row), flush=True)

    if args.out:
        args.out.write_text(json.dumps({'variant': args.variant, 'results': results}, indent=1))


if __name__ == '__main__':
    main()

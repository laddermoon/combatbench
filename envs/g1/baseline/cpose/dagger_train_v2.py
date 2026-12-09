"""Online DAgger v2 — scaled to the full-AMASS compact library.

Changes vs v1:
  1. compact-MotionLib compatible (body_state/ref_state, no full-tensor decodes)
  2. rotating clip slices per round instead of exhaustive passes (cost control)
  3. fp16 end-to-end aggregation on CPU; training data stays fp16 on GPU
     (no fp32 concatenation spike -> no OOM at 30M+ rows)
  4. fixed gradient steps per round (cost decoupled from data growth);
     uniform subsample when the aggregate exceeds --train-cap rows

Usage:
    cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python ../dagger_train_v2.py \
        --run_dir runs/amass_full_001 --bc ../bc_data/bc_v2.pt \
        --init ../bc_runs/v2/student_bc.pt \
        --rounds 12 --out ../dagger_runs/v3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

_spec = importlib.util.spec_from_file_location(
    "cpose_v2", "/data1/mono/things/combatbench/envs/g1/baseline/cpose/cpose_v2.py"
)
_cpose = importlib.util.module_from_spec(_spec)
sys.modules["cpose_v2"] = _cpose
_spec.loader.exec_module(_cpose)

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY  # noqa: E402
from unisupermimic.contracts.geometry import mat_to_quat, matvec  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.evaluate import make_actor_runner, make_eval_env  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.mdp import MAX_STEP_REWARD  # noqa: E402

SUPERMIMIC_TRACKED_BODY_NAMES = _cpose.SUPERMIMIC_TRACKED_BODY_NAMES
cpose_encode_clip = _cpose.cpose_encode_clip
flatten_cpose_clip = _cpose.flatten_cpose_clip


class StudentMLP(nn.Module):
    def __init__(self, hidden=(512, 256, 128), in_dim=207, out_dim=29):
        super().__init__()
        layers, prev = [], in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ELU()]
            prev = width
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def student_inputs(record, mdp, motion, a_prev):
    state = mdp.codec.unflatten(record["s"])
    pos, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    rt = rotation.transpose(-1, -2)
    proprio = torch.cat(
        (
            matvec(rt, lin_vel),
            matvec(rt, ang_vel),
            -rotation[..., 2, :],
            joint_pos - mdp.default_q,
            joint_vel,
            a_prev,
            pos[..., 2:3],
        ),
        -1,
    )
    frames = record["f"]
    fut = motion.future_frames(frames, 5)
    E = frames.shape[0]
    body_p, body_R, _, _ = motion.body_state(fut.reshape(-1))
    body_p = body_p.reshape(E, 5, *body_p.shape[1:])
    body_q = mat_to_quat(body_R.reshape(E, 5, *body_R.shape[1:]))
    ref_state = motion.ref_state(frames)
    anchor_R = ref_state[1]
    anchor_xy = ref_state[0][..., :2]
    anchor_yaw = torch.atan2(anchor_R[..., 1, 0], anchor_R[..., 0, 0])
    clip = cpose_encode_clip(
        {"body_pos_w": body_p, "body_quat_w": body_q},
        anchor_xy,
        anchor_yaw,
        body_names=SUPERMIMIC_TRACKED_BODY_NAMES,
    )
    return torch.cat((proprio, flatten_cpose_clip(clip)), dim=-1)


def train_student(xh, yh, device, steps=15000, batch=8192, lr=3e-4, hidden=(512, 256, 128)):
    """xh/yh: fp16 tensors already on device. Fixed-step training, batch-wise renorm."""
    model = StudentMLP(tuple(hidden)).to(device)
    # chunked fp32 accumulation: a full xh.float() copy is 17+ GB at scale
    nrows = xh.shape[0]
    s1 = torch.zeros(xh.shape[1], dtype=torch.float64, device=device)
    s2 = torch.zeros(xh.shape[1], dtype=torch.float64, device=device)
    for start in range(0, nrows, 1_000_000):
        chunk = xh[start:start + 1_000_000].float()
        s1 += chunk.sum(0).double()
        s2 += chunk.square().sum(0).double()
    mean = (s1 / nrows).float()
    var = (s2 / nrows - (s1 / nrows).square()).clamp_min(0)
    std = var.sqrt().float().clamp_min(1e-6)
    del s1, s2
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    n = xh.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), device=device)
        xb = (xh[idx].float() - mean) / std
        loss = torch.nn.functional.mse_loss(model(xb), yh[idx].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model, mean, std


@torch.inference_mode()
def rollout_round(env, mdp, motion, teacher_runner, model, x_mean, x_std, device, slice_clips):
    """Student-driven pass over the given clip subset; returns rows + reward stats."""
    clip_order = slice_clips
    ordered_starts = motion.clip_start[clip_order].clone()
    num_clips = len(clip_order)
    num_envs = int(env.num_envs)
    _, reset_info = env.reset_to_frames(ordered_starts[:num_envs].clone())
    current = reset_info[STATE_KEY]
    teacher_runner.restart(current)
    a_prev = torch.zeros(num_envs, mdp.codec.action_dim, device=device)

    returns = torch.zeros(len(motion.names), device=device)
    steps = torch.zeros(len(motion.names), dtype=torch.int64, device=device)
    failed = torch.zeros(len(motion.names), dtype=torch.bool, device=device)
    assigned = clip_order[:num_envs].to(device).clone()
    next_clip = num_envs

    xs, ys = [], []
    while bool((assigned >= 0).any()):
        teacher_action = teacher_runner.act(current).to(device)
        x = student_inputs(current, mdp, motion, a_prev)
        active = assigned >= 0
        active_ids = active.nonzero(as_tuple=False).flatten()
        xs.append(x[active_ids].cpu())
        ys.append(teacher_action[active_ids].cpu())

        action = model((x - x_mean) / x_std)
        state = env.step(action)
        transition = state.info[TRANSITION_KEY]
        active_clips = assigned[active_ids]
        returns[active_clips] += transition["r"][active_ids]
        steps[active_clips] += 1
        failed[active_clips] |= transition["term"][active_ids]
        current = state.info[STATE_KEY]
        a_prev = action.detach().clone()

        completed = (transition["done"] & active).nonzero(as_tuple=False).flatten()
        reset_count = min(completed.numel(), num_clips - next_clip)
        if reset_count:
            reset_ids = completed[:reset_count]
            reset_clips = clip_order[next_clip : next_clip + reset_count].to(assigned.device)
            _, reset_info = env.reset_to_frames(
                ordered_starts[next_clip : next_clip + reset_count], env_ids=reset_ids
            )
            current = reset_info[STATE_KEY]
            teacher_runner.restart_rows(current, reset_ids)
            assigned[reset_ids] = reset_clips
            a_prev[reset_ids] = 0.0
            next_clip += reset_count
        if reset_count < completed.numel():
            assigned[completed[reset_count:]] = -1

    slice_clip_ids = clip_order.to(device)
    max_returns = (motion.clip_len[slice_clip_ids] - 1).float() * MAX_STEP_REWARD
    normalized = returns[slice_clip_ids] / max_returns
    stats = {
        "norm_return": normalized.mean().item(),
        "n_failed": int(failed[slice_clip_ids].sum().item()),
        "rows": int(sum(t.shape[0] for t in xs)),
    }
    return torch.cat(xs), torch.cat(ys), stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--bc", type=Path, required=True, help="bc data blob (round-0 rows)")
    parser.add_argument("--init", type=Path, default=None)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--train-steps", type=int, default=15000)
    parser.add_argument("--train-cap", type=int, default=30_000_000, help="max rows fed to trainer")
    parser.add_argument("--slice-frac", type=float, default=0.25)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--hidden", type=str, default="512,256,128")
    parser.add_argument("--train-clips", type=Path, default=None,
                        help="json with train_idx list; slices restricted to these clips (holdout experiments)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    hidden = tuple(int(w) for w in args.hidden.split(","))
    device = torch.device("cuda")
    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=args.num_envs, default_num_envs=16384)
    mdp = env.supermimic_mdp
    motion = mdp.motion
    checkpoint = torch.load(args.run_dir / "last.pt", map_location=device, weights_only=True)
    teacher_runner = make_actor_runner(env, checkpoint)

    bc = torch.load(args.bc, weights_only=False)
    x_bc = torch.cat((bc["proprio97"], bc["cpose110"]), -1)   # fp16 cpu
    y_bc = bc["action29"]                                      # fp16 cpu
    print(f"bc rows: {x_bc.shape[0]/1e6:.1f}M", flush=True)

    if args.init:
        blob = torch.load(args.init, map_location=device, weights_only=True)
        model = StudentMLP(hidden, blob["in_dim"], blob["out_dim"]).to(device)
        model.load_state_dict(blob["model"])
        x_mean, x_std = blob["x_mean"].to(device), blob["x_std"].to(device)
    else:
        model, x_mean, x_std = None, None, None

    # rotating slices over length-sorted clips: strided assignment keeps each
    # slice length-diverse
    num_clips_total = len(motion.names)
    clip_order_full = motion.clip_len.argsort(descending=True, stable=True)
    if args.train_clips is not None:
        keep = torch.tensor(json.loads(Path(args.train_clips).read_text())["train_idx"], dtype=torch.long)
        keep_set = torch.zeros(num_clips_total, dtype=torch.bool)
        keep_set[keep] = True
        clip_order_full = clip_order_full[keep_set.to(clip_order_full.device)[clip_order_full]]
        print(f"holdout active: training restricted to {len(clip_order_full)}/{num_clips_total} clips", flush=True)
    n_slices = max(1, round(1.0 / args.slice_frac))
    slices = [clip_order_full[k::n_slices] for k in range(n_slices)]
    print(f"{num_clips_total} clips in {n_slices} slices of ~{len(slices[0])}", flush=True)

    round_xs, round_ys = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    for rnd in range(args.rounds):
        t0 = time.time()
        if model is None:
            xh = x_bc.to(device)
            yh = y_bc.to(device)
            model, x_mean, x_std = train_student(xh, yh, device, steps=args.train_steps, hidden=hidden)
            del xh, yh
            torch.cuda.empty_cache()
        slice_clips = slices[rnd % n_slices]
        x_new, y_new, stats = rollout_round(
            env, mdp, motion, teacher_runner, model, x_mean, x_std, device, slice_clips
        )
        round_xs.append(x_new.half())
        round_ys.append(y_new.half())
        # aggregate: bc + all rounds, fp16, cpu -> gpu; subsample if over cap
        x_cat = torch.cat([x_bc] + round_xs).half()
        y_cat = torch.cat([y_bc] + round_ys).half()
        total_rows = x_cat.shape[0]
        if total_rows > args.train_cap:
            sel = torch.randperm(total_rows)[: args.train_cap]
            x_cat, y_cat = x_cat[sel], y_cat[sel]
        xh = x_cat.to(device)
        yh = y_cat.to(device)
        del x_cat, y_cat
        model, x_mean, x_std = train_student(xh, yh, device, steps=args.train_steps, hidden=hidden)
        with torch.no_grad():
            se, cnt = 0.0, 0
            for start in range(0, xh.shape[0], 65536):
                xb = (xh[start:start+65536].float() - x_mean) / x_std
                se += torch.nn.functional.mse_loss(model(xb), yh[start:start+65536].float(), reduction="sum").item()
                cnt += xb.shape[0]
            train_mse = se / cnt
        del xh, yh
        torch.cuda.empty_cache()
        row = {
            "round": rnd,
            "rollout_norm_return": stats["norm_return"],
            "rollout_failed": stats["n_failed"],
            "slice_clips": int(len(slice_clips)),
            "round_rows": stats["rows"],
            "total_rows": int(total_rows),
            "train_mse_agg": train_mse,
            "seconds": time.time() - t0,
        }
        log.append(row)
        print(json.dumps(row), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "hidden": hidden,
                "x_mean": x_mean.cpu(),
                "x_std": x_std.cpu(),
                "in_dim": 207,
                "out_dim": 29,
                "round": rnd,
            },
            args.out / f"student_r{rnd}.pt",
        )
        (args.out / "dagger_log.json").write_text(json.dumps(log, indent=1))

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

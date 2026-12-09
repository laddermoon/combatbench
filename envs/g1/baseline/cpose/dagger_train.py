"""Online DAgger training of the CPose student (DAGGER_DESIGN step 3).

Per round:
  1. Student-driven rollout through all clips (wall-clock reference, one env per
     clip, terminator on fall). Teacher labels every student-visited state via
     ActorRunner — its internal obs history is fed with the student trajectory,
     which is exactly the DAgger expert-labeling convention.
  2. Rows (proprio97+cpose110 -> teacher action) are aggregated into the
     growing dataset.
  3. Student is retrained from scratch on ALL rounds' data (BC is seconds-cheap).
The rollout tracking reward per round doubles as the eval metric.

Usage:
    cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python ../dagger_train.py \
        --run_dir runs/combat_full_001 --init ../bc_runs/v1/student_bc.pt \
        --rounds 8 --out ../dagger_runs/v1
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
        # hidden widths are passed explicitly from main()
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
    body_q = mat_to_quat(motion._body_R[fut])
    anchor_R = motion.root_R[frames]
    anchor_xy = motion.root_p[frames][..., :2]
    anchor_yaw = torch.atan2(anchor_R[..., 1, 0], anchor_R[..., 0, 0])
    clip = cpose_encode_clip(
        {"body_pos_w": motion._body_p[fut], "body_quat_w": body_q},
        anchor_xy,
        anchor_yaw,
        body_names=SUPERMIMIC_TRACKED_BODY_NAMES,
    )
    return torch.cat((proprio, flatten_cpose_clip(clip)), dim=-1)


def train_student(x, y, device, epochs=40, batch=8192, lr=3e-4, init=None, hidden=(512, 256, 128)):
    model = StudentMLP(tuple(hidden)).to(device)
    if init is not None:
        model.load_state_dict(init)
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-6)
    xh = x.half()  # fp16 storage halves the dominant memory term; per-batch renorm in fp32
    yh = y.half()
    del x, y
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    n = xh.shape[0]
    steps = ((n + batch - 1) // batch) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            xb = (xh[idx].float() - mean) / std
            loss = torch.nn.functional.mse_loss(model(xb), yh[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model, mean, std


@torch.inference_mode()
def rollout_round(env, mdp, motion, teacher_runner, model, x_mean, x_std, device):
    """One student-driven pass over all clips; returns rows + tracking reward stats."""
    num_clips = len(motion.names)
    clip_order = motion.clip_len.argsort(descending=True, stable=True)
    ordered_starts = motion.clip_start[clip_order].clone()
    _, reset_info = env.reset_to_frames(ordered_starts[: env.num_envs].clone())
    current = reset_info[STATE_KEY]
    teacher_runner.restart(current)
    num_envs = int(env.num_envs)
    a_prev = torch.zeros(num_envs, mdp.codec.action_dim, device=device)

    returns = torch.zeros(num_clips, device=device)
    steps = torch.zeros(num_clips, dtype=torch.int64, device=device)
    failed = torch.zeros(num_clips, dtype=torch.bool, device=device)
    assigned = clip_order[:num_envs].to(device)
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

    max_returns = (motion.clip_len - 1).float() * MAX_STEP_REWARD
    normalized = returns / max_returns
    stats = {
        "norm_return": normalized.mean().item(),
        "n_failed": int(failed.sum().item()),
        "rows": int(sum(t.shape[0] for t in xs)),
    }
    return torch.cat(xs), torch.cat(ys), stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--init", type=Path, default=None, help="BC-initialized student blob")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", type=str, default="512,256,128")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    hidden = tuple(int(w) for w in args.hidden.split(","))
    device = torch.device("cuda")
    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=430, default_num_envs=16384)
    mdp = env.supermimic_mdp
    motion = mdp.motion
    checkpoint = torch.load(args.run_dir / "last.pt", map_location=device, weights_only=True)
    teacher_runner = make_actor_runner(env, checkpoint)

    # round-0 dataset: the offline BC data (teacher-driven states)
    xs_all = [torch.cat((torch.load("/data1/dev/unisupermimic_ws/bc_data/bc_v1.pt", weights_only=False)["proprio97"].float(),
                         torch.load("/data1/dev/unisupermimic_ws/bc_data/bc_v1.pt", weights_only=False)["cpose110"].float()), -1)]
    ys_all = [torch.load("/data1/dev/unisupermimic_ws/bc_data/bc_v1.pt", weights_only=False)["action29"].float()]

    if args.init:
        blob = torch.load(args.init, map_location=device, weights_only=True)
        model = StudentMLP(hidden, blob["in_dim"], blob["out_dim"]).to(device)
        model.load_state_dict(blob["model"])
        x_mean, x_std = blob["x_mean"].to(device), blob["x_std"].to(device)
    else:
        model, x_mean, x_std = None, None, None

    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    for rnd in range(args.rounds):
        t0 = time.time()
        if model is None:
            # cold start: train round-0 student on offline data only
            x = xs_all[0].to(device)
            y = ys_all[0].to(device)
            model, x_mean, x_std = train_student(x, y, device, epochs=args.epochs, hidden=hidden)
        x_new, y_new, stats = rollout_round(
                env, mdp, motion, teacher_runner, model, x_mean, x_std, device
            )
        xs_all.append(x_new)
        ys_all.append(y_new)
        x = torch.cat(xs_all).to(device)
        y = torch.cat(ys_all).to(device)
        # retrain from scratch on the aggregated dataset (DAgger canonical)
        init_state = None
        model, x_mean, x_std = train_student(x, y, device, epochs=args.epochs, init=init_state, hidden=hidden)
        with torch.no_grad():
            se, cnt = 0.0, 0
            for start in range(0, x.shape[0], 65536):
                xb = (x[start:start+65536].half().float() - x_mean) / x_std
                se += torch.nn.functional.mse_loss(model(xb), y[start:start+65536], reduction="sum").item()
                cnt += xb.shape[0]
            train_mse = se / cnt
        row = {
            "round": rnd,
            "rollout_norm_return": stats["norm_return"],
            "rollout_failed": stats["n_failed"],
            "round_rows": stats["rows"],
            "total_rows": int(x.shape[0]),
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
        # keep tensors on cpu to bound gpu memory
        xs_all = [t.cpu() for t in xs_all]
        ys_all = [t.cpu() for t in ys_all]

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

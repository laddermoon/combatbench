"""Closed-loop evaluation of the BC student in the mjwarp env.

Same deterministic full-clip protocol as the teacher evaluation: every clip
from frame 0, wall-clock reference, reward = the env's dense tracking reward —
directly comparable to the teacher's 0.808 norm return / 18 failed.

Usage:
    cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python ../eval_student.py \
        --run_dir runs/combat_full_001 --student ../bc_runs/v1/student_bc.pt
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


def student_inputs(record: dict, mdp, motion, a_prev: torch.Tensor) -> torch.Tensor:
    """proprio97 + cpose110 for the current record, exactly as at data-gen time."""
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
    body_q = mat_to_quat(motion.body_state(fut.reshape(-1))[1].reshape(*fut.shape, -1, 3, 3))
    ref_state = motion.ref_state(frames)
    anchor_R = ref_state[1]
    anchor_xy = ref_state[0][..., :2]
    anchor_yaw = torch.atan2(anchor_R[..., 1, 0], anchor_R[..., 0, 0])
    clip = cpose_encode_clip(
        {"body_pos_w": motion.body_state(fut.reshape(-1))[0].reshape(*fut.shape, -1, 3), "body_quat_w": body_q},
        anchor_xy,
        anchor_yaw,
        body_names=SUPERMIMIC_TRACKED_BODY_NAMES,
    )
    return torch.cat((proprio, flatten_cpose_clip(clip)), dim=-1)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=430)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-clips", type=int, default=0)
    args = parser.parse_args()

    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=args.num_envs, default_num_envs=16384)
    device = torch.device(env.device)
    mdp = env.supermimic_mdp
    motion = mdp.motion

    blob = torch.load(args.student, map_location=device, weights_only=True)
    model = StudentMLP(tuple(blob["hidden"]), blob["in_dim"], blob["out_dim"]).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    x_mean = blob["x_mean"].to(device)
    x_std = blob["x_std"].to(device)

    num_clips = len(motion.names)
    if args.max_clips:
        num_clips = min(num_clips, args.max_clips)
    clip_order = motion.clip_len.argsort(descending=True, stable=True)[:num_clips]
    ordered_starts = motion.clip_start[clip_order].clone()
    _, reset_info = env.reset_to_frames(ordered_starts[: env.num_envs].clone())
    current = reset_info[STATE_KEY]
    a_prev = torch.zeros(env.num_envs, mdp.codec.action_dim, device=device)

    total_lib_clips = len(motion.names)
    returns = torch.zeros(total_lib_clips, device=device)
    steps = torch.zeros(total_lib_clips, dtype=torch.int64, device=device)
    failed = torch.zeros(total_lib_clips, dtype=torch.bool, device=device)
    assigned = clip_order[: env.num_envs].to(device).clone()
    next_clip = env.num_envs
    num_envs = int(env.num_envs)
    t0 = time.time()

    while bool((assigned >= 0).any()):
        x = student_inputs(current, mdp, motion, a_prev)
        action = model((x - x_mean) / x_std)
        state = env.step(action)
        transition = state.info[TRANSITION_KEY]
        active = assigned >= 0
        active_ids = active.nonzero(as_tuple=False).flatten()
        active_clips = assigned[active_ids]
        returns[active_clips] += transition["r"][active_ids]
        steps[active_clips] += 1
        failed[active_clips] |= transition["term"][active_ids]
        current = state.info[STATE_KEY]
        a_prev = torch.where(active[:, None], action, torch.zeros_like(action))
        # rows that reset start with zero last-action, matching episode-start semantics
        a_prev = a_prev.detach().clone()

        completed = (transition["done"] & active).nonzero(as_tuple=False).flatten()
        reset_count = min(completed.numel(), num_clips - next_clip)
        if reset_count:
            reset_ids = completed[:reset_count]
            reset_clips = clip_order[next_clip : next_clip + reset_count].to(assigned.device)
            _, reset_info = env.reset_to_frames(
                ordered_starts[next_clip : next_clip + reset_count],
                env_ids=reset_ids,
            )
            current = reset_info[STATE_KEY]
            assigned[reset_ids] = reset_clips
            a_prev[reset_ids] = 0.0
            next_clip += reset_count
        if reset_count < completed.numel():
            assigned[completed[reset_count:]] = -1

    rolled_ids = clip_order.clone()
    max_returns = (motion.clip_len - 1).float() * MAX_STEP_REWARD
    normalized = returns / max_returns
    failed_idx = failed.nonzero(as_tuple=False).flatten().tolist()
    per_clip = {
        motion.names[i]: {
            "norm_return": normalized[i].item(),
            "frames": int(motion.clip_len[i].item()),
            "failed": bool(failed[i].item()),
        }
        for i in rolled_ids.cpu().tolist()
    }
    result = {
        "per_clip": per_clip,
        "norm_return": normalized[rolled_ids].mean().item(),
        "norm_return_framew": (returns[rolled_ids].sum() / max_returns[rolled_ids].sum()).item(),
        "n_failed": len(failed_idx),
        "failed": [motion.names[i] for i in failed_idx],
        "seconds": time.time() - t0,
    }
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

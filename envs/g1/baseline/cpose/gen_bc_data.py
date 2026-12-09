"""Generate offline BC dataset for the CPose student from teacher rollouts.

Runs the deterministic full-clip teacher evaluation loop (same structure as
unisupermimic_g1 evaluate.py) and records per step:

    proprio97   skill-env v1 actor observation, recomputed from the sim state
    cpose110    CPose v2 clip anchored at the CURRENT reference frame (spec 5.2)
    action29    teacher raw action (USM action space == mjlab scale formula)
    meta        clip id, global frame index, env step

Usage:
    cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python ../gen_bc_data.py \
        --run_dir runs/combat_full_001 --out ../bc_data/bc_v1.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

import importlib.util  # noqa: E402

# Load cpose_v2 by file path: the codec is pure torch, but the combatbench
# package __init__ chain pulls in scipy/mujoco deps this venv does not need.
_spec = importlib.util.spec_from_file_location(
    "cpose_v2", "/data1/mono/things/combatbench/envs/g1/baseline/cpose/cpose_v2.py"
)
_cpose = importlib.util.module_from_spec(_spec)
sys.modules["cpose_v2"] = _cpose
_spec.loader.exec_module(_cpose)
SUPERMIMIC_TRACKED_BODY_NAMES = _cpose.SUPERMIMIC_TRACKED_BODY_NAMES
cpose_encode_clip = _cpose.cpose_encode_clip
flatten_cpose_clip = _cpose.flatten_cpose_clip
from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.evaluate import make_actor_runner, make_eval_env  # noqa: E402
from unisupermimic_g1.tasks.g1_super_mimic.mdp import MDP  # noqa: E402


from unisupermimic.contracts.geometry import mat_to_quat as mat_to_quat_wxyz  # noqa: E402


def proprio97(record: dict, mdp: MDP) -> torch.Tensor:
    """Skill-env v1 actor observation (97-dim) recomputed from the task state."""
    state = mdp.codec.unflatten(record["s"])
    pos, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    rt = rotation.transpose(-1, -2)
    from unisupermimic.contracts.geometry import matvec
    gravity = -rotation[..., 2, :]
    return torch.cat(
        (
            matvec(rt, lin_vel),          # [0:3]  base lin vel, pelvis frame
            matvec(rt, ang_vel),          # [3:6]  base ang vel, pelvis frame
            gravity,                       # [6:9]  projected gravity
            joint_pos - mdp.default_q,     # [9:38]
            joint_vel,                     # [38:67]
            record["a_prev"],              # [67:96]
            pos[..., 2:3],                 # [96:97] base height
        ),
        -1,
    )


def cpose110(frames: torch.Tensor, motion) -> torch.Tensor:
    """CPose v2 clip (flattened 110) anchored at each env's current reference frame."""
    fut = motion.future_frames(frames, 5)                    # (E, 5) global indices
    body_p = motion._body_p[fut]                             # (E, 5, 14, 3)
    body_R = motion._body_R[fut]                             # (E, 5, 14, 3, 3)
    body_q = mat_to_quat_wxyz(body_R)
    anchor_R = motion.root_R[frames]                         # (E, 3, 3)
    anchor_p = motion.root_p[frames]                         # (E, 3)
    anchor_xy = anchor_p[..., :2]
    anchor_yaw = torch.atan2(anchor_R[..., 1, 0], anchor_R[..., 0, 0])
    ref = {"body_pos_w": body_p, "body_quat_w": body_q}
    clip = cpose_encode_clip(
        ref, anchor_xy, anchor_yaw, body_names=SUPERMIMIC_TRACKED_BODY_NAMES
    )
    return flatten_cpose_clip(clip)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=430)
    args = parser.parse_args()

    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=args.num_envs, default_num_envs=16384)
    device = torch.device(env.device)
    checkpoint = torch.load(args.run_dir / "last.pt", map_location=device, weights_only=True)
    mdp = env.supermimic_mdp
    motion = mdp.motion
    runner = make_actor_runner(env, checkpoint)

    num_clips = len(motion.names)
    clip_order = motion.clip_len.argsort(descending=True, stable=True)
    ordered_starts = motion.clip_start[clip_order].clone()
    _, reset_info = env.reset_to_frames(ordered_starts[: env.num_envs].clone())
    current = reset_info[STATE_KEY]
    runner.restart(current)

    assigned = clip_order[: env.num_envs].to(device)
    next_clip = env.num_envs
    num_envs = int(env.num_envs)

    buf_proprio, buf_cpose, buf_action, buf_clip, buf_frame = [], [], [], [], []
    t0 = time.time()
    step_count = 0

    while bool((assigned >= 0).any()):
        action = runner.act(current)
        active = assigned >= 0
        active_ids = active.nonzero(as_tuple=False).flatten()
        if active_ids.numel():
            f = current["f"][active_ids]
            buf_proprio.append(proprio97({k: (v[active_ids] if isinstance(v, torch.Tensor) else v) for k, v in current.items()}, mdp).cpu())
            buf_cpose.append(cpose110(f, motion).cpu())
            buf_action.append(action[active_ids].cpu())
            buf_clip.append(assigned[active_ids].cpu())
            buf_frame.append(f.cpu())

        state = env.step(action.to(env.device))
        transition = state.info[TRANSITION_KEY]
        current = state.info[STATE_KEY]
        step_count += 1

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
            runner.restart_rows(current, reset_ids)
            assigned[reset_ids] = reset_clips
            next_clip += reset_count
        if reset_count < completed.numel():
            assigned[completed[reset_count:]] = -1

        if step_count % 200 == 0:
            rows = sum(t.shape[0] for t in buf_action)
            print(f"step {step_count}: {rows} rows, {time.time()-t0:.0f}s", flush=True)

    data = {
        "proprio97": torch.cat(buf_proprio).half(),
        "cpose110": torch.cat(buf_cpose).half(),
        "action29": torch.cat(buf_action).half(),
        "clip_id": torch.cat(buf_clip),
        "frame_idx": torch.cat(buf_frame),
        "clip_names": list(motion.names),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    rows = data["action29"].shape[0]
    print(f"saved {rows} rows -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

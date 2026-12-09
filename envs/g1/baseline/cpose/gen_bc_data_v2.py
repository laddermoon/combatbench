"""v2: BC dataset generation for the compact-library teacher (amass_full scale).

Same as gen_bc_data.py but compact-MotionLib compatible: body poses come from
motion.body_state() (FK-on-demand) instead of the non-compact _body_p arrays.

Usage:
    cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python ../gen_bc_data_v2.py \
        --run_dir runs/amass_full_001 --out ../bc_data/bc_v2.pt --num_envs 4096
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

import importlib.util  # noqa: E402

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
    state = mdp.codec.unflatten(record["s"])
    pos, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    rt = rotation.transpose(-1, -2)
    from unisupermimic.contracts.geometry import matvec
    gravity = -rotation[..., 2, :]
    return torch.cat(
        (
            matvec(rt, lin_vel),
            matvec(rt, ang_vel),
            gravity,
            joint_pos - mdp.default_q,
            joint_vel,
            record["a_prev"],
            pos[..., 2:3],
        ),
        -1,
    )


def cpose110(frames: torch.Tensor, motion) -> torch.Tensor:
    fut = motion.future_frames(frames, 5)                    # (E, 5) global indices
    body_p, body_R, _, _ = motion.body_state(fut.reshape(-1))
    E = frames.shape[0]
    body_p = body_p.reshape(E, 5, *body_p.shape[1:])
    body_R = body_R.reshape(E, 5, *body_R.shape[1:])
    body_q = mat_to_quat_wxyz(body_R)
    ref_state = motion.ref_state(frames)
    anchor_R = ref_state[1]                                  # (E, 3, 3)
    anchor_xy = ref_state[0][..., :2]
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
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max-clips", type=int, default=0, help="cap library coverage (0=all)")
    args = parser.parse_args()

    env = make_eval_env(args.run_dir, backend="mjwarp", num_envs=args.num_envs, default_num_envs=16384)
    device = torch.device(env.device)
    checkpoint = torch.load(args.run_dir / "last.pt", map_location=device, weights_only=True)
    mdp = env.supermimic_mdp
    motion = mdp.motion
    runner = make_actor_runner(env, checkpoint)

    num_clips = len(motion.names)
    if args.max_clips:
        num_clips = min(num_clips, args.max_clips)
    clip_order = motion.clip_len.argsort(descending=True, stable=True)[:num_clips]
    ordered_starts = motion.clip_start[clip_order].clone()
    num_envs = int(env.num_envs)
    _, reset_info = env.reset_to_frames(ordered_starts[:num_envs].clone())
    current = reset_info[STATE_KEY]
    runner.restart(current)

    assigned = clip_order[:num_envs].to(device).clone()
    next_clip = num_envs

    buf_proprio, buf_cpose, buf_action, buf_clip, buf_frame = [], [], [], [], []
    t0 = time.time()
    step_count = 0

    from unisupermimic_g1.tasks.g1_super_mimic.mdp import MAX_STEP_REWARD
    total_clips = len(motion.names)
    ret = torch.zeros(total_clips, device=device)
    stp = torch.zeros(total_clips, dtype=torch.int64, device=device)
    fail = torch.zeros(total_clips, dtype=torch.bool, device=device)

    while bool((assigned >= 0).any()):
        action = runner.act(current)
        active = assigned >= 0
        active_ids = active.nonzero(as_tuple=False).flatten()
        if active_ids.numel():
            f = current["f"][active_ids]
            rec = {k: (v[active_ids] if isinstance(v, torch.Tensor) else v) for k, v in current.items()}
            buf_proprio.append(proprio97(rec, mdp).cpu())
            buf_cpose.append(cpose110(f, motion).cpu())
            buf_action.append(action[active_ids].cpu())
            buf_clip.append(assigned[active_ids].cpu())
            buf_frame.append(f.cpu())

        state = env.step(action.to(env.device))
        transition = state.info[TRANSITION_KEY]
        current = state.info[STATE_KEY]
        step_count += 1
        if active_ids.numel():
            ac = assigned[active_ids]
            ret[ac] += transition["r"][active_ids]
            stp[ac] += 1
            fail[ac] |= transition["term"][active_ids]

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

        if step_count % 500 == 0:
            rows = sum(t.shape[0] for t in buf_action)
            print(f"step {step_count}: {rows/1e6:.1f}M rows, {time.time()-t0:.0f}s, ret_sum {ret.sum().item():.2f}", flush=True)

    # teacher eval metrics over the rolled clips (same math as evaluate.py)
    rolled = clip_order.to(device)
    max_ret = (motion.clip_len[rolled] - 1).float() * MAX_STEP_REWARD
    norm = ret[rolled] / max_ret
    print("DBG ret_sum", ret.sum().item(), "ret[rolled][:5]", ret[rolled][:5].tolist(),
          "max_ret[:5]", max_ret[:5].tolist(), "norm mean", norm.mean().item(),
          "rolled[:5]", rolled[:5].tolist(), "clip_len dev", motion.clip_len.device, "ret dev", ret.device)
    eval_stats = {
        "clips_rolled": int(num_clips),
        "norm_return": norm.mean().item(),
        "norm_return_median": norm.median().item(),
        "n_failed": int(fail[rolled].sum().item()),
        "failed_names": [motion.names[i] for i in rolled[fail[rolled]].cpu().tolist()],
        "seconds": time.time() - t0,
    }
    print("EVAL " + json.dumps({k: v for k, v in eval_stats.items() if k != "failed_names"}), flush=True)
    import json as _json
    with open(str(args.out) + ".eval.json", "w") as f:
        _json.dump(eval_stats, f, indent=1)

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

"""Single-robot GenCoord tracking gate inside the combat GraphHarness.

Compares harness execution with the xmlswap reproduction baseline.  The motion
files are the unpadded originals (the frame-library copies carry 5 held tail
frames), staged into a temporary manifest because MotionLibrary requires local
relative paths.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
SCRIPTS = HERE.parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from graph_harness import GraphHarness  # noqa: E402
from gencoord_tracker import tracking_reward_gencoord  # noqa: E402

VENDOR_MOTIONS = HERE.parents[3] / 'supermimic/data/motions/amass_core_v1'
CASES = {
    'front_kick': ('accad_m2ma_kicks_g3_front_kick', 0.864),
    'roundhouse_body_right': ('accad_m2ma_kicks_g15_roundhouse_body_right', 0.686),
    'block_right_middle': ('accad_mawt_e16_block_right_middle', 0.943),
}


def use_reproduction_solver_compat() -> None:
    """Align iterative-contact solver knobs with the xmlswap reproduction env.

    The combat benchmark intentionally uses impratio=10 and 100 Newton iterations
    for friction-rich two-robot contact. The xmlswap baseline was produced with
    mjlab's single-robot tracking defaults (impratio=1, iterations=10,
    ls_iterations=20). The tracking gate is an integration-fidelity comparison
    against that baseline, so validation defaults to these solver knobs while
    leaving the production combat configuration untouched.
    """
    import mjlab_combat.env as combat_env_mod

    original = combat_env_mod.make_g1_combat_env_cfg

    def wrapped(*args, **kwargs):
        cfg = original(*args, **kwargs)
        cfg.sim.mujoco.impratio = 1.0
        cfg.sim.mujoco.iterations = 10
        cfg.sim.mujoco.ls_iterations = 20
        return cfg

    combat_env_mod.make_g1_combat_env_cfg = wrapped


def stage_manifest() -> tuple[tempfile.TemporaryDirectory, Path, dict[str, int]]:
    tmp = tempfile.TemporaryDirectory(prefix='gencoord_gate_')
    root = Path(tmp.name)
    rows = []
    lengths = {}
    for clip, _ in CASES.values():
        src = VENDOR_MOTIONS / f'{clip}.npz'
        dst = root / f'{clip}.npz'
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)
        with np.load(src) as z:
            n = int(z['joint_pos'].shape[0])
        lengths[clip] = n
        rows.append({'file': dst.name, 'frames': n})
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({
        'schema_version': 1,
        'fps': 50,
        'quaternion_order': 'wxyz',
        'clips': rows,
    }))
    return tmp, manifest, lengths


def exact_reset_robot_a(h: GraphHarness, motion_index: int) -> None:
    dev = h.device
    env_ids = torch.arange(h.num_envs, device=dev)
    mid = torch.full((h.num_envs,), motion_index, dtype=torch.long, device=dev)
    frame0 = torch.zeros(h.num_envs, dtype=torch.long, device=dev)
    xy, yaw, _ = h._robot_state('robot_a')
    h.graph_lib.anchor_at_jump(env_ids, 0, mid, frame0, xy, yaw)
    h.motion_id[:, 0] = motion_index
    h.frame_id[:, 0] = 0

    ref0 = h.graph_lib.get_frame(mid, frame0, 0)
    robot = h.env.scene['robot_a']
    joint_pos = ref0['joint_pos']
    joint_vel = ref0['joint_vel']
    soft = robot.data.soft_joint_pos_limits
    joint_pos = torch.clip(joint_pos, soft[:, :, 0], soft[:, :, 1])
    root_state = torch.cat((
        ref0['body_pos_w'][:, 0, :],
        ref0['body_quat_w'][:, 0, :],
        ref0['body_lin_vel_w'][:, 0, :],
        ref0['body_ang_vel_w'][:, 0, :],
    ), dim=-1)
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.write_root_state_to_sim(root_state)
    robot.reset()

    # Keep robot_b physically present but out of the way and motionless-ish.
    robot_b = h.env.scene['robot_b']
    pose_b = robot_b.data.root_link_pose_w.clone()
    pose_b[:, 0] = root_state[:, 0] + 2.5
    pose_b[:, 1] = root_state[:, 1] + 2.5
    robot_b.write_root_link_pose_to_sim(pose_b)
    robot_b.write_root_link_velocity_to_sim(torch.zeros((h.num_envs, 6), device=dev))
    h.env.sim.forward()
    h.env.sim.sense()


def validate_clip(h: GraphHarness, clip: str, motion_index: int, length: int) -> dict:
    dev = h.device
    h.env.reset()
    exact_reset_robot_a(h, motion_index)
    robot = h.env.scene['robot_a']
    soft_limits = robot.data.soft_joint_pos_limits
    zero_b = torch.zeros(h.num_envs, 29, device=dev)
    last_action = torch.zeros(h.num_envs, 29, device=dev)
    ret = torch.zeros(h.num_envs, device=dev)
    min_z = torch.full((h.num_envs,), 10.0, device=dev)
    max_root_err = torch.zeros(h.num_envs, device=dev)
    step_rewards = []
    root_errors = []

    with torch.inference_mode():
        for _ in range(length):
            ref_goal = h.graph_lib.get_future_strided(
                h.motion_id[:, 0], h.frame_id[:, 0], 0, horizon=10, stride=5, lead=0)
            action = h.gencoord.act(robot, ref_goal)
            joint_action = torch.cat((action, zero_b), dim=-1)
            h.env.step(joint_action)

            ref_now = h.graph_lib.get_future_strided(
                h.motion_id[:, 0], h.frame_id[:, 0], 0, horizon=1, stride=1, lead=0)
            rew = tracking_reward_gencoord(
                robot, ref_now, action, last_action, soft_limits, dt=h.env.step_dt)
            ret += rew
            step_rewards.append(float(rew[0].item()))
            err = (robot.data.body_link_pos_w[:, 0] - ref_now['body_pos_w'][:, 0, 0]).norm(dim=-1)
            root_errors.append(float(err[0].item()))
            max_root_err = torch.maximum(max_root_err, err)
            min_z = torch.minimum(min_z, robot.data.root_link_pos_w[:, 2])
            last_action = action.clone()
            maxlen = h.graph_lib.lengths()[h.motion_id[:, 0]] - 1
            h.frame_id[:, 0] = torch.minimum(h.frame_id[:, 0] + 1, maxlen)

    steps = float(length)
    out = {
        'clip': clip,
        'steps': length,
        'return': float(ret[0].item()),
        'norm_return_cfg': float(ret[0].item() / (0.1 * steps)),
        'min_pelvis_z': float(min_z[0].item()),
        'max_root_err': float(max_root_err[0].item()),
        'step_rewards': step_rewards,
        'root_errors': root_errors,
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=HERE.parent / 'gencoord_tracking_gate.json')
    p.add_argument('--solver', choices=('compat', 'combat'), default='compat',
                   help='compat matches the xmlswap baseline solver; combat uses the production benchmark solver')
    args = p.parse_args()
    if args.solver == 'compat':
        use_reproduction_solver_compat()

    tmp, manifest, lengths = stage_manifest()
    with tmp:
        h = GraphHarness(num_envs=1, device=args.device, seed=args.seed,
                         auto_reset=False, lib=manifest.parent,
                         padded_manifest=manifest, tracker='gencoord')
        results = {}
        for case, (clip, baseline) in CASES.items():
            names = h.graph_lib.lib.names
            mid = names.index(clip)
            row = validate_clip(h, clip, mid, lengths[clip])
            row['xmlswap_baseline'] = baseline
            row['degradation'] = baseline - row['norm_return_cfg']
            row['pass'] = row['degradation'] < 0.05
            results[case] = row
            print(f"[gate] {case}: {row['norm_return_cfg']:.4f} "
                  f"baseline {baseline:.3f} degradation {row['degradation']:+.4f} "
                  f"pass={row['pass']}", flush=True)
        payload = {'solver': args.solver, 'cases': results, 'pass': all(r['pass'] for r in results.values())}
        args.out.write_text(json.dumps(payload, indent=2) + '\n')
        print('[gate] overall pass=', payload['pass'], 'out=', args.out, flush=True)
        h.env.close()
    raise SystemExit(0 if payload['pass'] else 2)


if __name__ == '__main__':
    main()

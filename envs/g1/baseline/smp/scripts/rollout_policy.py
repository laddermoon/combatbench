#!/usr/bin/env python3
"""Roll out a trained pure-SMP PPO policy and record an MJLab video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import torch

THIS = Path(__file__).resolve()
SMP_ROOT = THIS.parents[1]
sys.path.insert(0, str(SMP_ROOT))

from ppoframework.models import GaussianActor  # noqa: E402
from smp.env_wrapper import G1SMPVecEnv, SMPVecEnvConfig  # noqa: E402
from smp.gsi import GSIInitialStateSampler  # noqa: E402
from smp.motion_lib import RoboStrikerMotionLib  # noqa: E402
from smp.obs_norm import NormedGaussianActor, ObsNormalizer  # noqa: E402
from smp.prior import load_tinymdm_prior  # noqa: E402

DATA = "/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker"
G1_XML = "/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"


def infer_actor_spec(state: dict, checkpoint_path: str, activation_override: str = "auto"):
    linear_shapes = []
    for key, value in state.items():
        if "mean_net." not in key or not key.endswith(".weight") or value.ndim != 2:
            continue
        parts = key.split(".")
        if not parts[-2].isdigit():
            continue
        linear_shapes.append((int(parts[-2]), tuple(value.shape)))
    if not linear_shapes:
        raise ValueError("checkpoint does not contain actor mean_net weights")
    linear_shapes.sort()
    obs_dim = linear_shapes[0][1][1]
    hidden_dims = [shape[0] for _, shape in linear_shapes[:-1]]
    action_dim = linear_shapes[-1][1][0]

    activation_name = activation_override
    if activation_name == "auto":
        cfg_path = Path(checkpoint_path).resolve().parent / "policy_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            activation_name = cfg.get("resolved_actor_activation") or "auto"
    if activation_name == "auto":
        activation_name = "relu" if hidden_dims == [1024, 512] else "elu"
    activation = torch.nn.ReLU if activation_name == "relu" else torch.nn.ELU
    return obs_dim, action_dim, hidden_dims, activation, activation_name


def load_actor(path: str, device: torch.device, activation_override: str = "auto"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    idx = int(ckpt.get("trainable_policy_id", 0))
    state = ckpt["population"][idx]
    obs_dim, action_dim, hidden_dims, activation, activation_name = infer_actor_spec(
        state, path, activation_override
    )
    base = GaussianActor(
        obs_dim,
        action_dim,
        hidden_dims=hidden_dims,
        init_log_std=-2.995732273553991,
        activation=activation,
    )
    if any(k.startswith("actor.") for k in state):
        norm = ObsNormalizer(obs_dim, device=device, clip=10.0)
        actor = NormedGaussianActor(base, norm)
    else:
        actor = base
    actor = actor.to(device)
    actor.load_state_dict(state)
    actor.eval()
    actor._rollout_activation_name = activation_name
    actor._rollout_hidden_dims = hidden_dims
    return actor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prior-model", default=None, help="optional; enables SDS diagnostics")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--initialization", choices=("rsi", "gsi"), default="rsi")
    ap.add_argument("--actor-activation", choices=("auto", "relu", "elu"), default="auto")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--stochastic", action="store_false", dest="deterministic")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--continue-after-reset", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    cfg = SMPVecEnvConfig(
        data_dir=DATA,
        g1_xml=G1_XML,
        num_envs=1,
        device=args.device,
        seed=args.seed,
        render_mode="rgb_array",
        initialization=args.initialization,
    )
    sampler = None
    prior = None
    if args.prior_model:
        prior = load_tinymdm_prior(args.prior_model, dev)
    if args.initialization == "gsi":
        if prior is None:
            raise ValueError("--prior-model is required for GSI rollout")
        kin_lib = RoboStrikerMotionLib(DATA, G1_XML, device=dev)
        sampler = GSIInitialStateSampler(prior, kin_lib, dev, buffer_size=16, batch_size=16, num_inference_steps=10)
    env = G1SMPVecEnv(cfg, initial_sampler=sampler)
    actor = load_actor(args.checkpoint, dev, args.actor_activation)

    actor_obs, _ = env.reset()
    writer = imageio.get_writer(out / "rollout.mp4", fps=int(round(50 / args.frame_skip)), codec="libx264", quality=8)
    frame = env.env.render()
    if frame is not None:
        writer.append_data(frame)
    sds_vals = []
    smp_vals = []
    root_h = []
    root_pos_hist = []
    key_pos_hist = []
    action_hist = []
    root_lin_speeds = []
    root_ang_speeds = []
    joint_vel_meanabs = []
    joint_vel_maxabs = []
    done_step = None
    termination = None
    for step in range(args.steps):
        flat = actor_obs[:, 0, :]
        with torch.no_grad():
            actor_out = actor.sample(flat)
            action = actor_out.mean if args.deterministic else actor_out.actions
        st = env.step(action.reshape(1, 1, 29))
        if prior is not None:
            with torch.no_grad():
                disc = st.evidence["disc_obs"][:, 0].reshape(1, 10, 204)
                norm_disc = prior.normalize(disc).reshape(1, -1)
                sds = prior.ESM_SDS_loss(norm_x_obs=norm_disc, t_lst=[22, 15, 8]).mean(dim=-1)
                reward = torch.exp(-sds * 6.0)
            smp_vals.append(float(reward[0].cpu()))
            sds_vals.append(float(sds[0].cpu()))
        root_pos, _, root_vel, root_ang_vel, _, _, key_pos = env._physical_state()
        root_h.append(float(root_pos[0, 2].cpu()))
        root_pos_hist.append(root_pos[0].detach().cpu())
        key_pos_hist.append(key_pos[0].detach().cpu())
        action_hist.append(action.reshape(-1).detach().cpu())
        root_lin_speeds.append(float(root_vel[0].norm().cpu()))
        root_ang_speeds.append(float(root_ang_vel[0].norm().cpu()))
        joint_vel = env.robot.data.joint_vel[0]
        joint_vel_meanabs.append(float(joint_vel.abs().mean().cpu()))
        joint_vel_maxabs.append(float(joint_vel.abs().max().cpu()))
        if args.frame_skip == 1 or step % args.frame_skip == 0:
            frame = env.env.render()
            if frame is not None:
                writer.append_data(frame)
        if bool(st.env_done[0].cpu()):
            done_step = step
            termination = "timeout" if bool(st.truncated[0, 0].cpu()) else "contact"
            if not args.continue_after_reset:
                break
        actor_obs = st.next_obs
    writer.close()
    root_positions = torch.stack(root_pos_hist)
    key_positions = torch.stack(key_pos_hist)
    actions = torch.stack(action_hist)
    if root_positions.shape[0] > 1:
        root_xy_delta = (root_positions[1:, :2] - root_positions[:-1, :2]).norm(dim=-1)
        root_xy_path_length = float(root_xy_delta.sum())
        key_delta = (key_positions[1:] - key_positions[:-1]).norm(dim=-1)
        key_path_lengths = key_delta.sum(dim=0)
        action_diff = (actions[1:] - actions[:-1]).abs()
        action_step_diff_meanabs = float(action_diff.mean())
        action_step_diff_maxabs = float(action_diff.max())
    else:
        root_xy_path_length = 0.0
        key_path_lengths = torch.zeros(key_positions.shape[1])
        action_step_diff_meanabs = 0.0
        action_step_diff_maxabs = 0.0
    key_net_displacements = (key_positions[-1] - key_positions[0]).norm(dim=-1)
    key_xyz_range_norms = (key_positions.max(dim=0).values - key_positions.min(dim=0).values).norm(dim=-1)
    dynamics = {
        "root_lin_speed_mean": sum(root_lin_speeds) / len(root_lin_speeds),
        "root_lin_speed_max": max(root_lin_speeds),
        "root_ang_speed_mean": sum(root_ang_speeds) / len(root_ang_speeds),
        "root_ang_speed_max": max(root_ang_speeds),
        "root_xy_path_length": root_xy_path_length,
        "root_xy_net_displacement": float((root_positions[-1, :2] - root_positions[0, :2]).norm()),
        "joint_vel_meanabs_mean": sum(joint_vel_meanabs) / len(joint_vel_meanabs),
        "joint_vel_meanabs_max": max(joint_vel_meanabs),
        "joint_vel_maxabs_max": max(joint_vel_maxabs),
        "action_meanabs": float(actions.abs().mean()),
        "action_maxabs": float(actions.abs().max()),
        "action_step_diff_meanabs": action_step_diff_meanabs,
        "action_step_diff_maxabs": action_step_diff_maxabs,
    }
    for i, name in enumerate(("torso", "left_wrist", "right_wrist", "left_ankle", "right_ankle")):
        dynamics[f"key/{name}_net_displacement"] = float(key_net_displacements[i])
        dynamics[f"key/{name}_path_length"] = float(key_path_lengths[i])
        dynamics[f"key/{name}_xyz_range_norm"] = float(key_xyz_range_norms[i])
    result = {
        "checkpoint": args.checkpoint,
        "initialization": args.initialization,
        "actor_hidden_dims": actor._rollout_hidden_dims,
        "actor_activation": actor._rollout_activation_name,
        "steps_executed": step + 1,
        "sim_time_s": (step + 1) * 0.02,
        "done_step": done_step,
        "termination": termination,
        "root_height_mean": sum(root_h) / len(root_h),
        "root_height_min": min(root_h),
        **dynamics,
        "video": str(out / "rollout.mp4"),
    }
    if sds_vals:
        result.update({
            "sds_mean": sum(sds_vals) / len(sds_vals),
            "sds_max": max(sds_vals),
            "sds_last100_mean": sum(sds_vals[-100:]) / len(sds_vals[-100:]),
            "smp_reward_mean_unnormalized": sum(smp_vals) / len(smp_vals),
        })
    (out / "rollout_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    env.close()


if __name__ == "__main__":
    main()

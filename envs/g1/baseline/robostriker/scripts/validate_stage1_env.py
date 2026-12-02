"""Validate the RoboStriker Stage1 MJLab tracking environment interface."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_robostriker.env_cfg import robostriker_stage1_tracking_env_cfg


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--num-envs", type=int, default=8)
  parser.add_argument("--steps", type=int, default=32)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument(
    "--output",
    type=str,
    default=str(Path(__file__).parents[1] / "artifacts" / "phase1" / "stage1_env_validation.json"),
  )
  args = parser.parse_args()

  cfg = robostriker_stage1_tracking_env_cfg()
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  obs, _ = env.reset()
  cmd = env.command_manager.get_term("motion")

  command = cmd.command
  num_frames = cmd.cfg.num_future_frames + 1
  jp = command[:, : num_frames * 29].reshape(args.num_envs, num_frames, 29)
  jv = command[:, num_frames * 29 :].reshape(args.num_envs, num_frames, 29)
  current_jp = cmd.joint_pos
  current_jv = cmd.joint_vel
  jp0_err = (jp[:, 0] - current_jp).abs().max().item()
  # Current-frame velocity is always valid before the end of a clip.
  jv0_err = (jv[:, 0] - current_jv).abs().max().item()

  rollout = {
    "reward_min": float("inf"),
    "reward_max": float("-inf"),
    "terminated_count": 0,
    "truncated_count": 0,
    "nonfinite_actor": 0,
    "nonfinite_critic": 0,
  }
  action = torch.zeros(args.num_envs, env.action_manager.total_action_dim, device=args.device)
  start = time.perf_counter()
  for _ in range(args.steps):
    obs, reward, terminated, truncated, _ = env.step(action)
    rollout["reward_min"] = min(rollout["reward_min"], float(reward.min().item()))
    rollout["reward_max"] = max(rollout["reward_max"], float(reward.max().item()))
    rollout["terminated_count"] += int(terminated.sum().item())
    rollout["truncated_count"] += int(truncated.sum().item())
    rollout["nonfinite_actor"] += int((~torch.isfinite(obs["actor"])).sum().item())
    rollout["nonfinite_critic"] += int((~torch.isfinite(obs["critic"])).sum().item())
  elapsed = time.perf_counter() - start

  # Force every env to the final frame and verify upstream end-of-clip command
  # semantics: repeated current position frames and all-zero velocity frames.
  cmd.time_steps.copy_(cmd.motion_set.traj_lengths[cmd.traj_ids] - 1)
  end_command = cmd.command
  end_jp = end_command[:, : num_frames * 29].reshape(args.num_envs, num_frames, 29)
  end_jv = end_command[:, num_frames * 29 :].reshape(args.num_envs, num_frames, 29)
  end_current = cmd.joint_pos
  end_pos_repeat_err = (end_jp - end_current.unsqueeze(1)).abs().max().item()
  end_vel_max_abs = end_jv.abs().max().item()

  report = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "num_envs": args.num_envs,
    "device": args.device,
    "steps": args.steps,
    "shapes": {
      "actor_obs": list(obs["actor"].shape),
      "critic_obs": list(obs["critic"].shape),
      "command": list(command.shape),
      "action": list(action.shape),
    },
    "expected_shapes": {"actor_obs": 428, "critic_obs": 554, "command": 290, "action": 29},
    "motion_set": {
      "trajectory_count": cmd.motion_set.traj_count,
      "fps": cmd.motion_set.fps,
      "min_length": int(cmd.motion_set.traj_lengths.min().item()),
      "max_length": int(cmd.motion_set.traj_lengths.max().item()),
      "total_frames": int(cmd.motion_set.traj_lengths.sum().item()),
      "tracked_bodies": list(cmd.cfg.body_names),
      "anchor_body": cmd.cfg.anchor_body_name,
    },
    "future_frame_consistency": {
      "joint_pos_current_frame_max_abs_err": jp0_err,
      "joint_vel_current_frame_max_abs_err": jv0_err,
      "num_future_frames": cmd.cfg.num_future_frames,
      "end_clip_joint_pos_repeat_max_abs_err": end_pos_repeat_err,
      "end_clip_joint_vel_max_abs": end_vel_max_abs,
    },
    "sampling": {
      "trajectory_ids_after_reset": cmd.traj_ids.detach().cpu().tolist(),
      "time_steps_after_rollout": cmd.time_steps.detach().cpu().tolist(),
      "unique_trajectories_after_reset": len(torch.unique(cmd.traj_ids).tolist()),
    },
    "zero_action_rollout": rollout,
    "wall_time_s": elapsed,
    "steps_per_second": args.steps / elapsed,
    "checks": {
      "actor_shape_ok": obs["actor"].shape[1] == 428,
      "critic_shape_ok": obs["critic"].shape[1] == 554,
      "command_shape_ok": command.shape[1] == 290,
      "action_shape_ok": action.shape[1] == 29,
      "motion_count_ok": cmd.motion_set.traj_count == 86,
      "future_frame_current_joint_pos_ok": jp0_err < 1e-5,
      "future_frame_current_joint_vel_ok": jv0_err < 1e-5,
      "end_clip_joint_pos_repeat_ok": end_pos_repeat_err < 1e-5,
      "end_clip_joint_vel_zero_ok": end_vel_max_abs < 1e-7,
      "finite_obs_ok": rollout["nonfinite_actor"] == 0 and rollout["nonfinite_critic"] == 0,
    },
  }
  report["all_checks_passed"] = all(report["checks"].values())

  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
  print(json.dumps(report, indent=2, sort_keys=True))
  env.close()


if __name__ == "__main__":
  main()

"""Roll out a trained RoboStriker Stage1 checkpoint and record a video."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg

from mjlab_robostriker.env_cfg import robostriker_stage1_tracking_env_cfg


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--steps", type=int, default=400)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--out", type=str, required=True)
  parser.add_argument("--motion-file", type=str, default="", help="Optional single npz motion file to evaluate.")
  args = parser.parse_args()

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)

  env_cfg = robostriker_stage1_tracking_env_cfg(play=True)
  # Make play/rollout deterministic at the reference frame; upstream fixed-init
  # evaluation does not apply RSI joint perturbations.
  env_cfg.commands["motion"].joint_position_range = (0.0, 0.0)
  if args.motion_file:
    env_cfg.commands["motion"].motion_file = args.motion_file
  env_cfg.scene.num_envs = 1
  env_cfg.seed = args.seed
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(env, clip_actions=None)

  agent_cfg = unitree_g1_tracking_ppo_runner_cfg()
  agent_cfg.logger = "tensorboard"
  agent_cfg.upload_model = False
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  video_path = out / "stage1_rollout.mp4"
  fps = int(round(1.0 / env.unwrapped.step_dt))
  writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)
  obs = env.get_observations()
  frame = env.unwrapped.render()
  frames_written = 0
  if frame is not None:
    writer.append_data(frame)
    frames_written += 1

  start = time.perf_counter()
  reward_sum = 0.0
  terminated_count = 0
  truncated_count = 0
  min_error_pos = float("inf")
  max_error_pos = 0.0
  mean_error_pos_sum = 0.0
  cmd = env.unwrapped.command_manager.get_term("motion")
  for step in range(args.steps):
    with torch.no_grad():
      action = policy(obs)
    obs, reward, dones, extras = env.step(action)
    reward_sum += float(reward[0].item())
    error_pos = float(cmd.metrics["error_anchor_pos"][0].item())
    min_error_pos = min(min_error_pos, error_pos)
    max_error_pos = max(max_error_pos, error_pos)
    mean_error_pos_sum += error_pos
    terminated_count += int(bool((dones.bool() & ~extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool)).bool())[0].item()))
    truncated_count += int(bool(extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool))[0].item()))
    frame = env.unwrapped.render()
    if frame is not None:
      writer.append_data(frame)
      frames_written += 1
  elapsed = time.perf_counter() - start
  writer.close()

  result = {
    "checkpoint": args.checkpoint,
    "video_path": str(video_path),
    "steps": args.steps,
    "sim_time_s": args.steps * env.unwrapped.step_dt,
    "frames_written": frames_written,
    "fps": fps,
    "reward_sum": reward_sum,
    "mean_reward_per_step": reward_sum / args.steps,
    "anchor_pos_error": {
      "min": min_error_pos,
      "max": max_error_pos,
      "mean": mean_error_pos_sum / args.steps,
    },
    "terminated_count": terminated_count,
    "truncated_count": truncated_count,
    "wall_time_s": elapsed,
  }
  (out / "stage1_rollout_result.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))
  env.close()


if __name__ == "__main__":
  main()

"""Roll out a Stage2 latent-distilled checkpoint and record a video."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import torch
import torch.nn.functional as F

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply
from mjlab_robostriker.env_cfg_stage2 import robostriker_stage2_latent_env_cfg
from mjlab_robostriker.stage2.models import StudentTeacherStage2Latent, UpdatingEmpiricalNormalization


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--steps", type=int, default=300)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--out", type=str, required=True)
  parser.add_argument("--motion-file", type=str, default="", help="Optional single npz motion file to evaluate.")
  parser.add_argument("--disable-tracking-terminations", action="store_true", help="Disable tracking-error terminations for physical-stability diagnostics.")
  parser.add_argument(
    "--latent-mode",
    choices=("prior-sample", "prior-mean", "encoder"),
    default="prior-mean",
    help="encoder is an oracle/debug upper bound; prior modes are deployable.",
  )
  args = parser.parse_args()

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  device = torch.device(args.device)
  ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  dims = ckpt["dims"]

  env_cfg = robostriker_stage2_latent_env_cfg(play=True)
  # Stage2 replaces the original actor/critic observation groups, so the base
  # tracking config's play-mode corruption disable does not apply to them.
  # Deployment evaluation should use clean proprioception/history.
  for group in env_cfg.observations.values():
    group.enable_corruption = False
  env_cfg.commands["motion"].joint_position_range = (0.0, 0.0)
  if args.motion_file:
    env_cfg.commands["motion"].motion_file = args.motion_file
  if args.disable_tracking_terminations:
    for key in ("anchor_pos", "anchor_ori", "ee_body_pos"):
      env_cfg.terminations.pop(key, None)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = args.seed
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")

  policy = StudentTeacherStage2Latent(
    num_student_obs=dims["student_obs"],
    num_teacher_obs=dims["teacher_obs"],
    num_encoder_obs=dims["encoder_obs"],
    num_prior_obs=dims["prior_obs"] * dims["prior_history_length"],
    num_actions=dims["actions"],
    latent_dim=dims["latent"],
  ).to(device)
  policy.load_state_dict(ckpt["model_state_dict"])
  policy.eval()

  student_norm = UpdatingEmpiricalNormalization(dims["student_obs"]).to(device)
  encoder_norm = UpdatingEmpiricalNormalization(dims["encoder_obs"] * dims["encoder_history_length"]).to(device)
  prior_norm = UpdatingEmpiricalNormalization(dims["prior_obs"] * dims["prior_history_length"]).to(device)
  student_norm.load_state_dict(ckpt["obs_norm_state_dict"])
  encoder_norm.load_state_dict(ckpt["encoder_obs_norm_state_dict"])
  prior_norm.load_state_dict(ckpt["prior_obs_norm_state_dict"])
  student_norm.eval(); encoder_norm.eval(); prior_norm.eval()

  video_path = out / "stage2_rollout.mp4"
  fps = int(round(1.0 / env.step_dt))
  writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)
  obs, _ = env.reset()
  frame = env.render()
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
  cmd = env.command_manager.get_term("motion")
  z_mean_abs_sum = 0.0
  z_norm_sum = 0.0
  base_height_sum = 0.0
  min_base_height = float("inf")
  uprightness_sum = 0.0
  min_uprightness = float("inf")
  robot = env.scene["robot"]
  prev_z = None
  prev_action = None
  z_step_l2_sum = 0.0
  z_step_cos_sum = 0.0
  action_step_l2_sum = 0.0
  temporal_count = 0

  for _ in range(args.steps):
    with torch.no_grad():
      student = student_norm(obs["policy"].to(device))
      enc_flat = obs["encoder"].reshape(1, -1).to(device)
      encoder = encoder_norm(enc_flat).reshape(1, dims["encoder_history_length"], -1)
      prior = prior_norm(obs["prior"].reshape(1, -1).to(device))
      if args.latent_mode == "encoder":
        z, _, _ = policy.encode(encoder[:, -1])
      elif args.latent_mode == "prior-sample":
        z, _, _ = policy.prior_encode(prior)
        z = F.normalize(z, dim=-1)
      else:
        prior_out = policy.prior(prior)
        z, _ = torch.chunk(prior_out, 2, dim=-1)
        z = F.normalize(z, dim=-1)
      action = policy.act_inference(torch.cat([student, z], dim=-1))
      z_mean_abs_sum += float(z.abs().mean().item())
      z_norm_sum += float(torch.linalg.vector_norm(z, dim=-1).mean().item())
      if prev_z is not None:
        z_step_l2_sum += float(torch.linalg.vector_norm(z - prev_z, dim=-1).mean().item())
        z_step_cos_sum += float(F.cosine_similarity(z, prev_z, dim=-1).mean().item())
        action_step_l2_sum += float(torch.linalg.vector_norm(action - prev_action, dim=-1).mean().item())
        temporal_count += 1
      prev_z = z.clone()
      prev_action = action.clone()

    obs, reward, terminated, truncated, _ = env.step(action)
    reward_sum += float(reward[0].item())
    error_pos = float(cmd.metrics["error_anchor_pos"][0].item())
    min_error_pos = min(min_error_pos, error_pos)
    max_error_pos = max(max_error_pos, error_pos)
    mean_error_pos_sum += error_pos
    base_height = float(robot.data.root_link_pos_w[0, 2].item())
    base_height_sum += base_height
    min_base_height = min(min_base_height, base_height)
    unit_z = torch.tensor([[0.0, 0.0, 1.0]], device=robot.data.root_link_quat_w.device)
    root_up = quat_apply(robot.data.root_link_quat_w[0:1], unit_z)[0, 2]
    uprightness = float(root_up.item())
    uprightness_sum += uprightness
    min_uprightness = min(min_uprightness, uprightness)
    terminated_count += int(bool(terminated[0].item()))
    truncated_count += int(bool(truncated[0].item()))
    frame = env.render()
    if frame is not None:
      writer.append_data(frame)
      frames_written += 1

  elapsed = time.perf_counter() - start
  writer.close()
  result = {
    "checkpoint": args.checkpoint,
    "latent_mode": args.latent_mode,
    "motion_file": args.motion_file,
    "disable_tracking_terminations": args.disable_tracking_terminations,
    "video_path": str(video_path),
    "steps": args.steps,
    "sim_time_s": args.steps * env.step_dt,
    "frames_written": frames_written,
    "fps": fps,
    "reward_sum": reward_sum,
    "mean_reward_per_step": reward_sum / args.steps,
    "anchor_pos_error": {"min": min_error_pos, "max": max_error_pos, "mean": mean_error_pos_sum / args.steps},
    "latent": {"mean_abs": z_mean_abs_sum / args.steps, "mean_l2_norm": z_norm_sum / args.steps},
    "temporal": {
      "z_step_l2_mean": z_step_l2_sum / max(temporal_count, 1),
      "z_step_cos_mean": z_step_cos_sum / max(temporal_count, 1),
      "action_step_l2_mean": action_step_l2_sum / max(temporal_count, 1),
    },
    "base_height": {"min": min_base_height, "mean": base_height_sum / args.steps},
    "root_uprightness": {"min": min_uprightness, "mean": uprightness_sum / args.steps},
    "terminated_count": terminated_count,
    "truncated_count": truncated_count,
    "wall_time_s": elapsed,
  }
  (out / "stage2_rollout_result.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))
  env.close()


if __name__ == "__main__":
  main()

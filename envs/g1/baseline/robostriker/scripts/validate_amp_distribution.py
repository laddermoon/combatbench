"""Diagnose AMP feature/logit distributions for zero-residual autopilot motion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from mjlab_combat import make_g1_combat_env
from mjlab_robostriker.stage3.amp import AMP_OBS_DIM, AMP_SINGLE_OBS_DIM, AMPDiscriminator, AMPHistory, extract_amp_frame_batch, load_amp_demo_buffer
from mjlab_robostriker.stage3.hierarchy import FrozenStage2LowLevel, extract_decoder_observation_batch
from mjlab_robostriker.stage2.models import UpdatingEmpiricalNormalization


def _finite(x: torch.Tensor) -> bool:
  return bool(torch.isfinite(x).all().item())


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--stage2-checkpoint", type=str, required=True)
  parser.add_argument("--stage3-checkpoint", type=str, required=True)
  parser.add_argument("--amp-motion-dir", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--seed", type=int, default=13)
  parser.add_argument("--num-envs", type=int, default=8)
  parser.add_argument("--steps", type=int, default=120)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()

  env = make_g1_combat_env(num_envs=args.num_envs, device=args.device, seed=args.seed, auto_reset=False)
  obs, _ = env.reset()
  ego = FrozenStage2LowLevel(args.stage2_checkpoint, num_envs=args.num_envs, device=args.device)
  opp = FrozenStage2LowLevel(args.stage2_checkpoint, num_envs=args.num_envs, device=args.device)
  ego_frame = extract_decoder_observation_batch(obs["actor_a"].to(args.device))
  opp_frame = extract_decoder_observation_batch(obs["actor_b"].to(args.device))
  ego.reset_history(ego_frame)
  opp.reset_history(opp_frame)
  amp_hist = AMPHistory(args.num_envs, args.device)
  amp_hist.reset(extract_amp_frame_batch(obs["actor_a"].to(args.device)))

  samples = torch.zeros(args.steps, args.num_envs, AMP_OBS_DIM, device=args.device)
  with torch.inference_mode():
    for step in range(args.steps):
      zero_z = torch.zeros(args.num_envs, ego.latent_dim, device=args.device)
      action_a, _ = ego.compute_action(obs["actor_a"].to(args.device), zero_z)
      action_b, _ = opp.compute_action(obs["actor_b"].to(args.device), zero_z)
      env_action = torch.cat([action_a, action_b], dim=-1)
      obs, _, terminated, time_out, _ = env.step(env_action)
      hist = amp_hist.append(obs["actor_a"].to(args.device))
      samples[step].copy_(hist)
      done = terminated | time_out
      done_ids = done.nonzero(as_tuple=True)[0]
      if done_ids.numel() > 0:
        obs, _ = env.reset(env_ids=done_ids)
        ego.reset_history(extract_decoder_observation_batch(obs["actor_a"].to(args.device)), done_ids)
        opp.reset_history(extract_decoder_observation_batch(obs["actor_b"].to(args.device)), done_ids)
        amp_hist.reset(extract_amp_frame_batch(obs["actor_a"].to(args.device)), done_ids)

  ckpt = torch.load(args.stage3_checkpoint, map_location="cpu", weights_only=False)
  amp_cfg = ckpt["amp_cfg"]
  disc = AMPDiscriminator(
    input_dim=AMP_OBS_DIM,
    hidden_dims=tuple(amp_cfg["discriminator_hidden_dims"]),
    activation=amp_cfg["discriminator_activation"],
  ).to(args.device)
  disc.load_state_dict(ckpt["amp_state"]["discriminator_state_dict"])
  disc.eval()
  normalizer = UpdatingEmpiricalNormalization(AMP_SINGLE_OBS_DIM).to(args.device)
  normalizer.load_state_dict(ckpt["amp_state"]["normalizer_state_dict"])
  normalizer.eval()

  default_joint_pos = env.scene["robot_a"].data.default_joint_pos[0].detach().cpu().numpy()
  demo_buffer, demo_meta = load_amp_demo_buffer(
    args.amp_motion_dir,
    default_joint_pos=default_joint_pos,
    device=args.device,
    max_clips=amp_cfg.get("motion_max_clips"),
  )
  agent = samples.reshape(-1, AMP_OBS_DIM)
  demo = demo_buffer.sample(agent.shape[0])

  mean = normalizer._mean
  std = normalizer._std
  eps = normalizer.eps
  def norm(x):
    return torch.cat([
      (x[:, :AMP_SINGLE_OBS_DIM] - mean) / (std + eps),
      (x[:, AMP_SINGLE_OBS_DIM:] - mean) / (std + eps),
    ], dim=-1)
  def reward(logits):
    prob = torch.sigmoid(logits)
    scale = float(amp_cfg["disc_reward_scale"])
    return -torch.log(torch.clamp(1.0 - prob, min=1e-4)).squeeze(-1) * scale

  with torch.no_grad():
    agent_logits = disc(norm(agent))
    demo_logits = disc(norm(demo))
    agent_rewards = reward(agent_logits)
    demo_rewards = reward(demo_logits)

  groups = {
    "base_ang_vel": slice(0, 3),
    "joint_pos_rel": slice(3, 32),
    "joint_vel": slice(32, 61),
  }
  group_stats = {}
  for name, sl in groups.items():
    # Compare statistics of the current frame slot; this avoids duplicating the
    # same feature distribution across both history positions in the report.
    cur_sl = slice(AMP_SINGLE_OBS_DIM + sl.start, AMP_SINGLE_OBS_DIM + sl.stop)
    a = agent[:, cur_sl]
    d = demo[:, cur_sl]
    group_stats[name] = {
      "agent_mean_abs": float(a.abs().mean().item()),
      "demo_mean_abs": float(d.abs().mean().item()),
      "agent_std_mean": float(a.std(dim=0).mean().item()),
      "demo_std_mean": float(d.std(dim=0).mean().item()),
      "mean_abs_error_of_means": float((a.mean(dim=0) - d.mean(dim=0)).abs().mean().item()),
    }

  result = {
    "all_agent_samples_finite": _finite(agent),
    "all_demo_samples_finite": _finite(demo),
    "num_agent_samples": int(agent.shape[0]),
    "num_demo_samples": int(demo.shape[0]),
    "demo_meta": demo_meta,
    "agent_logit_mean": float(agent_logits.mean().item()),
    "demo_logit_mean": float(demo_logits.mean().item()),
    "agent_reward_mean": float(agent_rewards.mean().item()),
    "demo_reward_mean": float(demo_rewards.mean().item()),
    "agent_classified_fake_frac": float((agent_logits < 0).to(torch.float32).mean().item()),
    "demo_classified_real_frac": float((demo_logits > 0).to(torch.float32).mean().item()),
    "group_stats": group_stats,
  }
  env.close()
  args.out.mkdir(parents=True, exist_ok=True)
  path = args.out / "amp_distribution_validation.json"
  path.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()

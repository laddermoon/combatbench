"""Diagnose whether a Stage2 prior is a steerable base for residual control.

The diagnostic rolls out the encoder oracle on a reference motion and, at each
oracle state, measures how the deployable prior mean relates to the oracle
latent direction, how much additive residual is required to reach that target,
and how sensitively the frozen decoder responds to corrective/random residuals.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mjlab.envs import ManagerBasedRlEnv
from mjlab_robostriker.env_cfg_stage2 import robostriker_stage2_latent_env_cfg
from mjlab_robostriker.stage2.models import StudentTeacherStage2Latent, UpdatingEmpiricalNormalization


def _stats(values: list[float]) -> dict[str, float]:
  arr = np.asarray(values, dtype=np.float64)
  return {
    "mean": float(arr.mean()),
    "std": float(arr.std()),
    "min": float(arr.min()),
    "p10": float(np.quantile(arr, 0.1)),
    "p50": float(np.quantile(arr, 0.5)),
    "p90": float(np.quantile(arr, 0.9)),
    "max": float(arr.max()),
  }


def _l2(x: torch.Tensor) -> float:
  return float(torch.linalg.vector_norm(x, dim=-1).mean().item())


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--motion-file", type=str, required=True)
  parser.add_argument("--out", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
    "--state-action-mode",
    choices=("encoder", "prior-mean"),
    default="encoder",
    help="Latent used to advance the environment. Oracle states use encoder; prior-mean exposes off-distribution closed-loop states.",
  )
  parser.add_argument("--handoff-step", type=int, default=None)
  parser.add_argument("--metrics-start-step", type=int, default=0)
  parser.add_argument(
    "--alphas",
    type=str,
    default="0,1,5,10,20,40,80,160",
    help="Comma-separated residual magnitudes used for decoder steerability probes.",
  )
  args = parser.parse_args()

  alphas = [float(x) for x in args.alphas.split(",") if x]
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  device = torch.device(args.device)
  torch.manual_seed(args.seed)

  ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  dims = ckpt["dims"]

  env_cfg = robostriker_stage2_latent_env_cfg(play=True)
  for group in env_cfg.observations.values():
    group.enable_corruption = False
  env_cfg.commands["motion"].joint_position_range = (0.0, 0.0)
  env_cfg.commands["motion"].motion_file = args.motion_file
  # The oracle should keep producing valid mid-motion states even if a transient
  # tracking error would otherwise trigger a reset.
  for key in ("anchor_pos", "anchor_ori", "ee_body_pos"):
    env_cfg.terminations.pop(key, None)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = args.seed
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)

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
  for param in policy.parameters():
    param.requires_grad_(False)

  student_norm = UpdatingEmpiricalNormalization(dims["student_obs"]).to(device)
  teacher_norm = UpdatingEmpiricalNormalization(dims["teacher_obs"]).to(device)
  encoder_norm = UpdatingEmpiricalNormalization(dims["encoder_obs"] * dims["encoder_history_length"]).to(device)
  prior_norm = UpdatingEmpiricalNormalization(dims["prior_obs"] * dims["prior_history_length"]).to(device)
  student_norm.load_state_dict(ckpt["obs_norm_state_dict"])
  teacher_norm.load_state_dict(ckpt["teacher_obs_norm_state_dict"])
  encoder_norm.load_state_dict(ckpt["encoder_obs_norm_state_dict"])
  prior_norm.load_state_dict(ckpt["prior_obs_norm_state_dict"])
  student_norm.eval(); teacher_norm.eval(); encoder_norm.eval(); prior_norm.eval()

  scalar_names = [
    "prior_encoder_mu_cos",
    "prior_encoder_sample_cos",
    "prior_encoder_angle_deg",
    "prior_raw_norm",
    "encoder_raw_norm",
    "unit_base_min_residual_norm",
    "raw_base_min_residual_norm",
    "action_l2_prior_vs_teacher",
    "action_l2_encmu_vs_teacher",
    "action_l2_encsample_vs_teacher",
    "action_l2_prior_vs_encmu",
    "action_mse_prior_vs_teacher",
    "action_mse_encmu_vs_teacher",
  ]
  scalars: dict[str, list[float]] = {name: [] for name in scalar_names}
  alpha_names = [
    "zcos_corr_to_encoder",
    "zcos_rand_to_encoder",
    "action_l2_corr_to_encmu",
    "action_l2_rand_to_encmu",
    "action_l2_corr_change_from_prior",
    "action_l2_rand_change_from_prior",
  ]
  alpha_scalars: dict[str, dict[str, list[float]]] = {
    str(alpha): {name: [] for name in alpha_names} for alpha in alphas
  }

  obs, _ = env.reset()
  start = time.perf_counter()
  with torch.no_grad():
    for step_idx in range(args.steps):
      student = student_norm(obs["policy"].to(device))
      teacher = teacher_norm(obs["teacher"].to(device))
      enc_flat = obs["encoder"].reshape(1, -1).to(device)
      encoder = encoder_norm(enc_flat).reshape(1, dims["encoder_history_length"], -1)
      prior = prior_norm(obs["prior"].reshape(1, -1).to(device))

      z_enc_sample, enc_mu, _ = policy.encode(encoder[:, -1])
      prior_out = policy.prior(prior)
      prior_mu, _ = torch.chunk(prior_out, 2, dim=-1)

      # Deployment Stage3 uses the raw prior mean as an additive base and only
      # normalizes after residual addition. p_unit is the zero-residual direction.
      p_raw = prior_mu
      p_unit = F.normalize(p_raw, dim=-1)
      e_mu = F.normalize(enc_mu, dim=-1)
      e_sample = F.normalize(z_enc_sample, dim=-1)

      cos_mu = F.cosine_similarity(p_unit, e_mu, dim=-1).clamp(-1.0, 1.0)
      cos_sample = F.cosine_similarity(p_unit, e_sample, dim=-1).clamp(-1.0, 1.0)
      angle = torch.acos(cos_mu) * 180.0 / torch.pi
      prior_norm_value = torch.linalg.vector_norm(p_raw, dim=-1)
      encoder_norm_value = torch.linalg.vector_norm(enc_mu, dim=-1)
      sin_theta = torch.sqrt((1.0 - cos_mu.square()).clamp(min=0.0))
      # For a unit base p, the minimum additive vector that exactly reaches unit
      # target e after normalization has norm sin(theta) when cos(theta)>0, and
      # approaches 1 for orthogonal/opposite targets. Scaling the raw base by r
      # scales the required correction by the same factor.
      unit_min_resid = torch.where(cos_mu > 0.0, sin_theta, torch.ones_like(sin_theta))
      raw_min_resid = prior_norm_value * unit_min_resid

      teacher_action = policy.evaluate(teacher)
      encmu_input = torch.cat([student, e_mu], dim=-1)
      encsample_input = torch.cat([student, e_sample], dim=-1)
      prior_input = torch.cat([student, p_unit], dim=-1)
      action_encmu = policy.act_inference(encmu_input)
      action_encsample = policy.act_inference(encsample_input)
      action_prior = policy.act_inference(prior_input)

      values = {
        "prior_encoder_mu_cos": float(cos_mu.mean().item()),
        "prior_encoder_sample_cos": float(cos_sample.mean().item()),
        "prior_encoder_angle_deg": float(angle.mean().item()),
        "prior_raw_norm": float(prior_norm_value.mean().item()),
        "encoder_raw_norm": float(encoder_norm_value.mean().item()),
        "unit_base_min_residual_norm": float(unit_min_resid.mean().item()),
        "raw_base_min_residual_norm": float(raw_min_resid.mean().item()),
        "action_l2_prior_vs_teacher": _l2(action_prior - teacher_action),
        "action_l2_encmu_vs_teacher": _l2(action_encmu - teacher_action),
        "action_l2_encsample_vs_teacher": _l2(action_encsample - teacher_action),
        "action_l2_prior_vs_encmu": _l2(action_prior - action_encmu),
        "action_mse_prior_vs_teacher": float(F.mse_loss(action_prior, teacher_action).item()),
        "action_mse_encmu_vs_teacher": float(F.mse_loss(action_encmu, teacher_action).item()),
      }
      collect_metrics = step_idx >= args.metrics_start_step
      if collect_metrics:
        for name, value in values.items():
          scalars[name].append(value)

      tangent = e_mu - cos_mu.unsqueeze(-1) * p_unit
      tangent_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
      corr_dir = torch.where(tangent_norm > 1e-6, tangent / tangent_norm.clamp_min(1e-6), torch.zeros_like(tangent))
      rand_dir = torch.randn_like(p_unit)
      rand_dir = F.normalize(rand_dir, dim=-1)

      if collect_metrics:
        for alpha in alphas:
          z_corr = F.normalize(p_raw + alpha * corr_dir, dim=-1)
          z_rand = F.normalize(p_raw + alpha * rand_dir, dim=-1)
          action_corr = policy.act_inference(torch.cat([student, z_corr], dim=-1))
          action_rand = policy.act_inference(torch.cat([student, z_rand], dim=-1))
          alpha_values = {
            "zcos_corr_to_encoder": float(F.cosine_similarity(z_corr, e_mu, dim=-1).mean().item()),
            "zcos_rand_to_encoder": float(F.cosine_similarity(z_rand, e_mu, dim=-1).mean().item()),
            "action_l2_corr_to_encmu": _l2(action_corr - action_encmu),
            "action_l2_rand_to_encmu": _l2(action_rand - action_encmu),
            "action_l2_corr_change_from_prior": _l2(action_corr - action_prior),
            "action_l2_rand_change_from_prior": _l2(action_rand - action_prior),
          }
          key = str(alpha)
          for name, value in alpha_values.items():
            alpha_scalars[key][name].append(value)

      use_encoder = args.state_action_mode == "encoder" or (
        args.handoff_step is not None and step_idx < args.handoff_step
      )
      step_action = action_encsample if use_encoder else action_prior
      obs, _reward, _terminated, _truncated, _ = env.step(step_action)

  elapsed = time.perf_counter() - start
  env.close()

  raw_min = np.asarray(scalars["raw_base_min_residual_norm"], dtype=np.float64)
  threshold_fractions = {
    str(th): float((raw_min <= th).mean()) for th in (1.0, 5.0, 10.0, 20.0, 40.0, 80.0)
  }
  result = {
    "checkpoint": args.checkpoint,
    "motion_file": args.motion_file,
    "steps": args.steps,
    "seed": args.seed,
    "wall_time_s": elapsed,
    "alphas": alphas,
    "state_action_mode": args.state_action_mode,
    "handoff_step": args.handoff_step,
    "metrics_start_step": args.metrics_start_step,
    "metrics": {name: _stats(values) for name, values in scalars.items()},
    "raw_min_residual_threshold_fraction": threshold_fractions,
    "alpha_sweep": {
      alpha: {name: _stats(values) for name, values in metric_values.items()}
      for alpha, metric_values in alpha_scalars.items()
    },
  }
  output_path = out / "stage2_residual_reachability.json"
  output_path.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps({"output": str(output_path), "wall_time_s": elapsed}, indent=2))


if __name__ == "__main__":
  main()

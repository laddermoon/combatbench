"""Validate the frozen combat-observation to RoboStriker decoder/prior adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab_combat import make_g1_combat_env
from mjlab_robostriker.combat_policy import (
  COMBAT_ACTOR_OBS_DIM,
  DECODER_OBS_DIM,
  RoboStrikerCombatPolicy,
  extract_amp_observation,
  extract_decoder_observation,
)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--policy-device", type=str, default="cpu")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=str, required=True)
  args = parser.parse_args()

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  env = make_g1_combat_env(num_envs=1, device=args.device, seed=args.seed, auto_reset=False)
  obs, _ = env.reset()
  checks: dict[str, object] = {}

  actor_a = obs["actor_a"][0].detach().cpu().numpy().astype(np.float32)
  actor_b = obs["actor_b"][0].detach().cpu().numpy().astype(np.float32)
  checks["reset_actor_a_shape"] = list(obs["actor_a"].shape)
  checks["reset_actor_b_shape"] = list(obs["actor_b"].shape)
  checks["actor_dim_correct"] = actor_a.shape == (COMBAT_ACTOR_OBS_DIM,) and actor_b.shape == (COMBAT_ACTOR_OBS_DIM,)
  checks["reset_obs_finite"] = bool(np.isfinite(actor_a).all() and np.isfinite(actor_b).all())
  checks["reset_last_action_a_zero"] = bool(np.allclose(actor_a[67:96], 0.0, atol=1e-7))
  checks["reset_last_action_b_zero"] = bool(np.allclose(actor_b[67:96], 0.0, atol=1e-7))
  checks["reset_hp_time"] = {
    "self_hp_norm_a": float(actor_a[149]),
    "opponent_hp_norm_a": float(actor_a[150]),
    "remaining_time_norm_a": float(actor_a[151]),
  }

  dec_a = extract_decoder_observation(actor_a)
  amp_a = extract_amp_observation(actor_a)
  checks["decoder_obs_dim_correct"] = dec_a.shape == (DECODER_OBS_DIM,)
  checks["amp_obs_dim_correct"] = amp_a.shape == (61,)
  checks["decoder_slice_semantics"] = {
    "base_ang_vel_matches": bool(np.allclose(dec_a[0:3], actor_a[3:6])),
    "joint_pos_matches": bool(np.allclose(dec_a[3:32], actor_a[9:38])),
    "joint_vel_matches": bool(np.allclose(dec_a[32:61], actor_a[38:67])),
    "last_action_matches": bool(np.allclose(dec_a[61:90], actor_a[67:96])),
  }

  rng = np.random.default_rng(args.seed)
  action_a = rng.uniform(-0.4, 0.4, size=29).astype(np.float32)
  action_b = rng.uniform(-0.4, 0.4, size=29).astype(np.float32)
  action = torch.from_numpy(np.concatenate([action_a, action_b])).to(device=env.device, dtype=torch.float32).unsqueeze(0)
  obs, _, _, _, _ = env.step(action)
  next_a = obs["actor_a"][0].detach().cpu().numpy().astype(np.float32)
  next_b = obs["actor_b"][0].detach().cpu().numpy().astype(np.float32)
  checks["action_echo_a_max_abs_error"] = float(np.max(np.abs(next_a[67:96] - action_a)))
  checks["action_echo_b_max_abs_error"] = float(np.max(np.abs(next_b[67:96] - action_b)))
  checks["action_echo_correct"] = bool(
    np.allclose(next_a[67:96], action_a, atol=1e-6) and np.allclose(next_b[67:96], action_b, atol=1e-6)
  )

  policy = RoboStrikerCombatPolicy(args.checkpoint, device=args.policy_device)
  policy.reset(args.seed)
  first_action = policy.act(actor_a)
  checks["policy_first_action"] = {
    "shape": list(first_action.shape),
    "finite": bool(np.isfinite(first_action).all()),
    "min": float(first_action.min()),
    "max": float(first_action.max()),
    "l2": float(np.linalg.norm(first_action)),
  }
  checks["prior_norm_finite"] = bool(
    torch.isfinite(policy.prior_norm._mean).all() and torch.isfinite(policy.prior_norm._std).all()
  )
  checks["student_norm_finite"] = bool(
    torch.isfinite(policy.student_norm._mean).all() and torch.isfinite(policy.student_norm._std).all()
  )

  # Pure adapter history-order test. MJLab backfills the first reset frame into
  # every slot, then keeps chronological order oldest -> newest.
  policy.reset(args.seed)
  f0 = np.zeros(90, dtype=np.float32)
  f1 = np.ones(90, dtype=np.float32)
  h0 = policy._update_history(f0).reshape(policy.prior_history_length, 90)
  h1 = policy._update_history(f1).reshape(policy.prior_history_length, 90)
  checks["history_first_frame_backfilled"] = bool(np.allclose(h0, 0.0))
  checks["history_newest_is_latest_frame"] = bool(np.allclose(h1[-1], f1))
  checks["history_oldest_remains_reset_frame_after_second_step"] = bool(np.allclose(h1[0], f0))

  all_bool_checks = []
  def collect(obj):
    if isinstance(obj, bool):
      all_bool_checks.append(obj)
    elif isinstance(obj, dict):
      for v in obj.values():
        collect(v)
    elif isinstance(obj, list):
      for v in obj:
        collect(v)
  for value in checks.values():
    collect(value)
  checks["all_passed"] = bool(all(all_bool_checks))
  (out / "combat_adapter_validation.json").write_text(json.dumps(checks, indent=2) + "\n")
  print(json.dumps(checks, indent=2))
  env.close()


if __name__ == "__main__":
  main()

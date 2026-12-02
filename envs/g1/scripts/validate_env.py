"""Fast contract validation for the MJLab G1 combat environment.

This is not a training benchmark. It checks the frozen observation/action interface,
termination wiring, and the contact-damage path with controlled robot placements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mjlab_combat import make_g1_combat_env
from mjlab_combat.terminations import FINISH_KO, WINNER_ROBOT_A


def _zero_action(env) -> torch.Tensor:
  return torch.zeros((1, 58), device=env.device)


def _place_robots(env, ax: float, bx: float, by: float = 0.0) -> None:
  robot_a = env.scene["robot_a"]
  robot_b = env.scene["robot_b"]
  pose_a = robot_a.data.root_link_pose_w.clone()
  pose_b = robot_b.data.root_link_pose_w.clone()
  pose_a[0, 0] = ax
  pose_b[0, 0] = bx
  pose_b[0, 1] = by
  robot_a.write_root_link_pose_to_sim(pose_a)
  robot_b.write_root_link_pose_to_sim(pose_b)
  zero_vel = torch.zeros((1, 6), device=env.device)
  robot_a.write_root_link_velocity_to_sim(zero_vel)
  robot_b.write_root_link_velocity_to_sim(zero_vel)
  env.sim.forward()
  env.sim.sense()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=11)
  parser.add_argument("--out", type=Path, default=Path("runs/contract_validation.json"))
  args = parser.parse_args()

  env = make_g1_combat_env(num_envs=1, device=args.device, seed=args.seed, auto_reset=False)
  checks: dict[str, object] = {}

  obs, _ = env.reset()
  checks["reset_obs_shapes"] = {k: list(v.shape) for k, v in obs.items()}
  assert obs["actor_a"].shape == (1, 152)
  assert obs["actor_b"].shape == (1, 152)
  assert obs["critic"].shape == (1, 339)
  assert all(bool(torch.isfinite(v).all().item()) for v in obs.values())
  assert float(obs["actor_a"][0, 149].item()) == 1.0
  assert float(obs["actor_a"][0, 150].item()) == 1.0
  assert float(obs["actor_a"][0, 151].item()) == 1.0
  assert float(obs["actor_a"][0, 67:96].abs().max().item()) == 0.0
  assert abs(float(obs["actor_a"][0, 96].item()) - 0.76) < 1e-5
  assert abs(float(obs["actor_a"][0, 97].item()) - 1.0) < 1e-5
  assert torch.allclose(obs["actor_a"][0, 98:101], torch.tensor([1.0, 0.0, 0.0], device=env.device), atol=1e-5)
  assert torch.allclose(obs["actor_b"][0, 98:101], torch.tensor([1.0, 0.0, 0.0], device=env.device), atol=1e-5)
  assert torch.allclose(obs["actor_a"][0, 101:104], torch.tensor([2.0, 0.0, 0.0], device=env.device), atol=1e-5)
  assert torch.allclose(obs["actor_b"][0, 101:104], torch.tensor([2.0, 0.0, 0.0], device=env.device), atol=1e-5)
  checks["reset_contract"] = "pass"

  # Verify A-first/B-second concatenated action routing and last-action echo.
  action = _zero_action(env)
  action[0, 0] = 0.3
  action[0, 29] = -0.4
  obs, _, terminated, time_out, extras = env.step(action)
  assert abs(float(obs["actor_a"][0, 67].item()) - 0.3) < 1e-5
  assert abs(float(obs["actor_b"][0, 67].item()) + 0.4) < 1e-5
  checks["action_echo"] = "pass"

  # Zero-action stability smoke.
  for _ in range(20):
    obs, _, terminated, time_out, extras = env.step(_zero_action(env))
  assert all(bool(torch.isfinite(v).all().item()) for v in obs.values())
  assert not bool(terminated[0].item())
  assert not bool(time_out[0].item())
  checks["zero_action_20_steps"] = "pass"

  # Negative damage control: at +/-0.2m the initial cross-contacts are hand-hand,
  # which must not cause damage because hands are not legal target parts.
  env.reset()
  _place_robots(env, ax=-0.2, bx=0.2, by=0.0)
  env.step(_zero_action(env))
  damage = env.scene["combat_damage"]
  hand_hand_damage_a = float(damage.damage_taken_a_total[0].item())
  hand_hand_damage_b = float(damage.damage_taken_b_total[0].item())
  assert hand_hand_damage_a == 0.0
  assert hand_hand_damage_b == 0.0
  checks["hand_hand_no_damage"] = {
    "damage_taken_a": hand_hand_damage_a,
    "damage_taken_b": hand_hand_damage_b,
  }

  # Positive damage control: lateral offset produces hand-vs-pelvis contacts.
  # Pelvis is part of the v1 torso target set, so both robots should lose HP.
  env.reset()
  _place_robots(env, ax=-0.1, bx=0.1, by=0.15)
  env.step(_zero_action(env))
  damage = env.scene["combat_damage"]
  damage_a = float(damage.damage_taken_a_total[0].item())
  damage_b = float(damage.damage_taken_b_total[0].item())
  assert damage_a > 0.0
  assert damage_b > 0.0
  assert float(damage.hp_a[0].item()) < 100.0
  assert float(damage.hp_b[0].item()) < 100.0
  checks["hand_pelvis_damage"] = {
    "damage_taken_a": damage_a,
    "damage_taken_b": damage_b,
    "hp_a": float(damage.hp_a[0].item()),
    "hp_b": float(damage.hp_b[0].item()),
  }

  # KO wiring check: directly forcing HP to zero is a control-plane test of
  # termination/extras semantics, not a physics damage test.
  env.reset()
  damage.hp_b[0] = 0.0
  _, _, terminated, time_out, extras = env.step(_zero_action(env))
  assert bool(terminated[0].item())
  assert not bool(time_out[0].item())
  assert int(extras["combat"]["finish_reason_code"][0].item()) == FINISH_KO
  assert int(extras["combat"]["winner_code"][0].item()) == WINNER_ROBOT_A
  checks["ko_termination"] = "pass"

  env.close()

  # Vectorized smoke: keypoint rotations previously had a num_envs>1 broadcasting
  # failure, so keep this as a regression check.
  parallel_env = make_g1_combat_env(num_envs=2, device=args.device, seed=args.seed + 1, auto_reset=False)
  parallel_obs, _ = parallel_env.reset()
  assert parallel_obs["actor_a"].shape == (2, 152)
  assert parallel_obs["actor_b"].shape == (2, 152)
  assert parallel_obs["critic"].shape == (2, 339)
  parallel_action = torch.zeros((2, 58), device=args.device)
  parallel_obs, _, _, _, _ = parallel_env.step(parallel_action)
  assert all(bool(torch.isfinite(v).all().item()) for v in parallel_obs.values())
  checks["parallel_num_envs_2"] = "pass"
  parallel_env.close()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()

"""Validate skill/combat proprioception and short-horizon dynamics parity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mjlab_combat import make_g1_combat_env
from mjlab_skill import make_g1_skill_env


def _align_combat_fixture(env) -> None:
  """Move robot_a to the skill spawn and robot_b inside the arena but out of reach for isolation."""
  robot_a = env.scene["robot_a"]
  robot_b = env.scene["robot_b"]
  pose_a = robot_a.data.root_link_pose_w.clone()
  pose_b = robot_b.data.root_link_pose_w.clone()
  pose_a[0, 0:2] = 0.0
  pose_b[0, 0] = 2.4
  pose_b[0, 1] = 0.0
  robot_a.write_root_link_pose_to_sim(pose_a)
  robot_b.write_root_link_pose_to_sim(pose_b)
  zero_vel = torch.zeros((1, 6), device=env.device)
  robot_a.write_root_link_velocity_to_sim(zero_vel)
  robot_b.write_root_link_velocity_to_sim(zero_vel)

  # Reset exact joint state to the shared G1 keyframe to remove any reset noise.
  for robot in (robot_a, robot_b):
    robot.write_joint_position_to_sim(robot.data.default_joint_pos.clone())
    robot.write_joint_velocity_to_sim(robot.data.default_joint_vel.clone())
  env.sim.forward()
  env.sim.sense()


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a - b).abs().max().item())


def _audit_actions(skill_env, combat_env) -> dict[str, object]:
  skill_term = skill_env.action_manager.get_term("joint_pos")
  combat_term = combat_env.action_manager.get_term("robot_a_joint_pos")
  checks = {
    "skill_action_dim": skill_term.action_dim,
    "combat_a_action_dim": combat_term.action_dim,
    "target_names_equal": list(skill_term.target_names) == list(combat_term.target_names),
    "target_ids_equal": torch.equal(skill_term.target_ids, combat_term.target_ids),
    "scale_max_abs_err": _max_abs(skill_term.scale, combat_term.scale),
    "offset_max_abs_err": _max_abs(skill_term.offset, combat_term.offset),
    "skill_clip_is_none": skill_term.cfg.clip is None,
    "combat_clip_is_none": combat_term.cfg.clip is None,
    "decimation_equal": skill_env.cfg.decimation == combat_env.cfg.decimation,
    "timestep_equal": skill_env.cfg.sim.mujoco.timestep == combat_env.cfg.sim.mujoco.timestep,
    "impratio_equal": skill_env.cfg.sim.mujoco.impratio == combat_env.cfg.sim.mujoco.impratio,
  }
  assert checks["skill_action_dim"] == checks["combat_a_action_dim"] == 29
  assert checks["target_names_equal"]
  assert checks["target_ids_equal"]
  assert checks["scale_max_abs_err"] == 0.0
  assert checks["offset_max_abs_err"] == 0.0
  assert checks["skill_clip_is_none"]
  assert checks["combat_clip_is_none"]
  assert checks["decimation_equal"]
  assert checks["timestep_equal"]
  assert checks["impratio_equal"]
  return checks


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=21)
  parser.add_argument("--steps", type=int, default=40)
  parser.add_argument("--out", type=Path, default=Path("runs/skill_combat_parity.json"))
  args = parser.parse_args()

  skill_env = make_g1_skill_env(num_envs=1, device=args.device, seed=args.seed, auto_reset=False)
  combat_env = make_g1_combat_env(num_envs=1, device=args.device, seed=args.seed, auto_reset=False)
  skill_obs, _ = skill_env.reset()
  combat_obs, _ = combat_env.reset()
  _align_combat_fixture(combat_env)
  combat_obs = combat_env.get_observations()

  report: dict[str, object] = {
    "action_audit": _audit_actions(skill_env, combat_env),
    "steps": args.steps,
    "seed": args.seed,
    "device": args.device,
  }

  initial_err = _max_abs(skill_obs["actor"], combat_obs["actor_a"][:, 0:97])
  initial_state_err = {
    "root_pos": _max_abs(
      skill_env.scene["robot"].data.root_link_pos_w,
      combat_env.scene["robot_a"].data.root_link_pos_w,
    ),
    "root_quat": _max_abs(
      skill_env.scene["robot"].data.root_link_quat_w,
      combat_env.scene["robot_a"].data.root_link_quat_w,
    ),
    "joint_pos": _max_abs(
      skill_env.scene["robot"].data.joint_pos,
      combat_env.scene["robot_a"].data.joint_pos,
    ),
    "joint_vel": _max_abs(
      skill_env.scene["robot"].data.joint_vel,
      combat_env.scene["robot_a"].data.joint_vel,
    ),
  }
  report["initial_obs_max_abs_err"] = initial_err
  report["initial_state_max_abs_err"] = initial_state_err

  # Deterministic pseudo-random action sequence shared exactly by both envs. Robot_b
  # receives zero action and is isolated far from robot_a.
  generator = torch.Generator(device=args.device)
  generator.manual_seed(args.seed)
  seq = torch.rand((args.steps, 29), device=args.device, generator=generator) * 0.4 - 0.2

  max_obs_err = initial_err
  max_root_pos_err = initial_state_err["root_pos"]
  max_joint_pos_err = initial_state_err["joint_pos"]
  max_joint_vel_err = initial_state_err["joint_vel"]
  finite = True
  for i in range(args.steps):
    a = seq[i].reshape(1, 29)
    combat_action = torch.cat([a, torch.zeros_like(a)], dim=-1)
    skill_obs, _, _, _, _ = skill_env.step(a)
    combat_obs, _, _, _, _ = combat_env.step(combat_action)
    finite &= bool(torch.isfinite(skill_obs["actor"]).all().item())
    finite &= bool(torch.isfinite(combat_obs["actor_a"]).all().item())
    max_obs_err = max(max_obs_err, _max_abs(skill_obs["actor"], combat_obs["actor_a"][:, 0:97]))
    max_root_pos_err = max(
      max_root_pos_err,
      _max_abs(
        skill_env.scene["robot"].data.root_link_pos_w,
        combat_env.scene["robot_a"].data.root_link_pos_w,
      ),
    )
    max_joint_pos_err = max(
      max_joint_pos_err,
      _max_abs(
        skill_env.scene["robot"].data.joint_pos,
        combat_env.scene["robot_a"].data.joint_pos,
      ),
    )
    max_joint_vel_err = max(
      max_joint_vel_err,
      _max_abs(
        skill_env.scene["robot"].data.joint_vel,
        combat_env.scene["robot_a"].data.joint_vel,
      ),
    )

  report["max_obs_max_abs_err"] = max_obs_err
  report["max_root_pos_max_abs_err"] = max_root_pos_err
  report["max_joint_pos_max_abs_err"] = max_joint_pos_err
  report["max_joint_vel_max_abs_err"] = max_joint_vel_err
  report["all_obs_finite"] = finite

  # These are numerical regression tolerances, not claims of bitwise equality.
  report["pass"] = bool(
    initial_err < 1e-5
    and max_obs_err < 2e-3
    and max_root_pos_err < 2e-3
    and max_joint_pos_err < 2e-3
    and max_joint_vel_err < 1e-2
    and finite
  )

  skill_env.close()
  combat_env.close()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()

"""Sanity-check CPose-only reward against correct/shuffled/zero intent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--manifest", type=Path, default=ROOT / "data/motions/boxing_20251226/manifest.json")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--num-envs", type=int, default=8)
  args = parser.parse_args()

  from scripts.eval_cpose import load_actor
  from sm_port.cpose import cpose_features
  from sm_port.cpose_reward import actual_step_cpose, cpose_tracking_reward
  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches
  from src.tasks.supermimic.config.task_cfg import FoundationConfig
  from src.tasks.supermimic.env import SuperMimicEnv
  from src.tasks.supermimic.models.kinematics import G1Kinematics
  import src.tasks.supermimic.models.kinematics as sm_kinematics

  apply_patches(proprio97=True, env="cb")
  sm_kinematics.robot_metadata = robot_metadata
  actor, saved = load_actor(args.checkpoint, args.device)
  env = SuperMimicEnv(
    FoundationConfig(
      robot="g1_29dof",
      manifest=args.manifest,
      num_envs=args.num_envs,
      seed=0,
      episode_length_s=1e9,
      terminate_on_failure=False,
      motion_anchor_ori_b=saved["config"].get("motion_anchor_ori_b", False),
    ),
    device=args.device,
  )
  kinematics = G1Kinematics(saved["robot_metadata"]).to(args.device)
  try:
    inputs, _ = env.reset(seed=0)
    rows = []
    with torch.no_grad():
      for step in range(args.steps):
        reference = inputs["future_reference"]
        target_clip = cpose_features(reference, body_names=env.library.body_names)
        target = target_clip[:, 1]
        state0 = env.read_state().clone()
        action = actor(inputs["history"], reference)
        inputs, dense_reward, terminated, truncated, extras = env.step(action)
        state1 = extras["transition"]["next_state"]
        bodies0 = kinematics(state0)
        bodies1 = kinematics(state1)
        actual = actual_step_cpose(state0, bodies0, state1, bodies1, body_names=env.library.body_names)
        joint_limits = kinematics.joint_limits
        variants = {
          "correct": target,
          "shuffle": target[torch.roll(torch.arange(len(target), device=target.device), 1)] if len(target) > 1 else torch.zeros_like(target),
          "zero": torch.zeros_like(target),
        }
        row = {"dense_reward": dense_reward.detach().cpu()}
        for name, goal in variants.items():
          reward, metrics = cpose_tracking_reward(
            actual, goal, state1, action, action, joint_limits
          )
          row[name] = reward.detach().cpu()
          for key in ("cpose_root_path_error", "cpose_limb_error", "cpose_torso_orientation_error"):
            row[f"{name}_{key}"] = metrics[key].detach().cpu()
        rows.append(row)
    print("step-aligned CPose reward sanity (mean per control step; dense reward is simulator reward)")
    for name in ("correct", "shuffle", "zero"):
      values = torch.cat([row[name] for row in rows])
      limb = torch.cat([row[f"{name}_cpose_limb_error"] for row in rows])
      root = torch.cat([row[f"{name}_cpose_root_path_error"] for row in rows])
      torso = torch.cat([row[f"{name}_cpose_torso_orientation_error"] for row in rows])
      print(
        f"{name:8s} reward={values.mean():.5f} p10={values.quantile(0.1):.5f} "
        f"limb_err={limb.mean():.4f} root_step_err={root.mean():.4f} torso_err={torso.mean():.4f}"
      )
    dense = torch.cat([row["dense_reward"] for row in rows])
    correct = torch.cat([row["correct"] for row in rows])
    centered_dense = dense - dense.mean()
    centered_correct = correct - correct.mean()
    corr = (centered_dense * centered_correct).mean() / (
      centered_dense.square().mean().sqrt() * centered_correct.square().mean().sqrt().clamp_min(1e-12)
    )
    print(f"dense_reward_mean={dense.mean():.5f} pearson(dense,cpose_correct)={float(corr):.3f}")
  finally:
    env.close()


if __name__ == "__main__":
  main()

"""Validate the RoboStriker Stage2 latent-distillation environment interface."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_robostriker.env_cfg_stage2 import robostriker_stage2_latent_env_cfg


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--num-envs", type=int, default=8)
  parser.add_argument("--steps", type=int, default=32)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument(
    "--output",
    type=str,
    default=str(Path(__file__).parents[1] / "artifacts" / "phase1" / "stage2_env_validation.json"),
  )
  args = parser.parse_args()

  cfg = robostriker_stage2_latent_env_cfg()
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  obs, _ = env.reset()
  action = torch.zeros(args.num_envs, env.action_manager.total_action_dim, device=args.device)
  nonfinite = {k: 0 for k in obs}
  start = time.perf_counter()
  for _ in range(args.steps):
    obs, _, _, _, _ = env.step(action)
    for k, v in obs.items():
      nonfinite[k] += int((~torch.isfinite(v)).sum().item())
  elapsed = time.perf_counter() - start
  shapes = {k: list(v.shape) for k, v in obs.items()}
  checks = {
    "teacher_shape_ok": shapes["teacher"][1] == 428,
    "student_shape_ok": shapes["policy"][1] == 90,
    "encoder_shape_ok": shapes["encoder"][1:] == [2, 554],
    "prior_shape_ok": shapes["prior"][1:] == [10, 90],
    "finite_obs_ok": all(v == 0 for v in nonfinite.values()),
  }
  report = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "num_envs": args.num_envs,
    "device": args.device,
    "steps": args.steps,
    "shapes": shapes,
    "nonfinite": nonfinite,
    "wall_time_s": elapsed,
    "checks": checks,
    "all_checks_passed": all(checks.values()),
  }
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
  print(json.dumps(report, indent=2, sort_keys=True))
  env.close()


if __name__ == "__main__":
  main()

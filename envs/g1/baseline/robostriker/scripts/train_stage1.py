"""Train RoboStriker Stage1 motion tracking in MJLab with rsl_rl."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg

from mjlab_robostriker.env_cfg import robostriker_stage1_tracking_env_cfg


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--max-iterations", type=int, default=None)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--run-name", type=str, default="")
  parser.add_argument(
    "--log-root",
    type=str,
    default=str(Path(__file__).parents[1] / "runs" / "stage1"),
  )
  parser.add_argument("--resume", type=str, default="")
  parser.add_argument("--save-interval", type=int, default=100)
  parser.add_argument("--smoke", action="store_true", help="Small fast validation run.")
  args = parser.parse_args()

  env_cfg = robostriker_stage1_tracking_env_cfg()
  env_cfg.scene.num_envs = 64 if args.smoke else args.num_envs
  env_cfg.seed = args.seed

  agent_cfg = unitree_g1_tracking_ppo_runner_cfg()
  agent_cfg.seed = args.seed
  agent_cfg.logger = "tensorboard"
  agent_cfg.upload_model = False
  agent_cfg.experiment_name = "robostriker_stage1"
  agent_cfg.run_name = args.run_name
  agent_cfg.save_interval = 2 if args.smoke else args.save_interval
  if args.max_iterations is not None:
    agent_cfg.max_iterations = args.max_iterations
  if args.smoke:
    agent_cfg.max_iterations = 4

  timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = Path(args.log_root).resolve() / agent_cfg.experiment_name / (
    timestamp + (f"_{args.run_name}" if args.run_name else "")
  )
  run_dir.mkdir(parents=True, exist_ok=True)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  metadata = {
    "timestamp": timestamp,
    "num_envs": env_cfg.scene.num_envs,
    "device": args.device,
    "seed": args.seed,
    "smoke": args.smoke,
    "episode_length_s": env_cfg.episode_length_s,
    "decimation": env_cfg.decimation,
    "motion_dir": env_cfg.commands["motion"].motion_file,
    "num_future_frames": env_cfg.commands["motion"].num_future_frames,
    "agent": asdict(agent_cfg),
  }
  (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n")

  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), str(run_dir), args.device)
  if args.resume:
    print(f"[INFO] Resuming from {args.resume}")
    runner.load(args.resume)
  print(f"[INFO] Logging to {run_dir}")
  runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()

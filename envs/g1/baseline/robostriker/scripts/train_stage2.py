"""Train RoboStriker Stage2 latent distillation in MJLab."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv

from mjlab_robostriker.env_cfg_stage2 import robostriker_stage2_latent_env_cfg
from mjlab_robostriker.stage2.runner import Stage2LatentDistillationRunner


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--teacher-checkpoint", type=str, required=True)
  parser.add_argument("--num-envs", type=int, default=1024)
  parser.add_argument("--max-iterations", type=int, default=1000)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--run-name", type=str, default="")
  parser.add_argument("--save-interval", type=int, default=250)
  parser.add_argument("--num-steps-per-env", type=int, default=24)
  parser.add_argument("--init-from", type=str, default="", help="Optional Stage2 checkpoint used to initialize student/encoder/prior and normalizers.")
  parser.add_argument("--start-kl", type=float, default=0.01)
  parser.add_argument("--end-kl", type=float, default=0.001)
  parser.add_argument("--warmup-iters", type=int, default=3000)
  parser.add_argument("--anneal-iters", type=int, default=6000)
  parser.add_argument(
    "--prior-rollout-fraction",
    type=float,
    default=0.0,
    help="Fraction of envs using deployable prior latent for rollout actions each step (DAgger-style scheduled sampling).",
  )
  parser.add_argument(
    "--log-root",
    type=str,
    default=str(Path(__file__).parents[1] / "runs" / "stage2"),
  )
  parser.add_argument("--smoke", action="store_true")
  parser.add_argument(
    "--kl-mode",
    type=str,
    default="forward",
    choices=("forward", "inverse", "forward_normalized", "inverse_normalized"),
    help="Prior/encoder KL direction and whether Gaussian means are normalized before the KL.",
  )
  args = parser.parse_args()

  env_cfg = robostriker_stage2_latent_env_cfg()
  env_cfg.scene.num_envs = 64 if args.smoke else args.num_envs
  env_cfg.seed = args.seed
  timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = Path(args.log_root).resolve() / "robostriker_stage2_latent" / (
    timestamp + (f"_{args.run_name}" if args.run_name else "")
  )
  run_dir.mkdir(parents=True, exist_ok=True)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  runner = Stage2LatentDistillationRunner(
    env=env,
    teacher_checkpoint=args.teacher_checkpoint,
    log_dir=run_dir,
    device=args.device,
    num_steps_per_env=args.num_steps_per_env,
    save_interval=args.save_interval,
    kl_mode=args.kl_mode,
    start_kl=args.start_kl,
    end_kl=args.end_kl,
    warmup_iters=args.warmup_iters,
    anneal_iters=args.anneal_iters,
    init_from=args.init_from or None,
    prior_rollout_fraction=args.prior_rollout_fraction,
  )
  metadata = {
    "timestamp": timestamp,
    "num_envs": env_cfg.scene.num_envs,
    "device": args.device,
    "seed": args.seed,
    "smoke": args.smoke,
    "teacher_checkpoint": args.teacher_checkpoint,
    "max_iterations": args.max_iterations,
    "num_steps_per_env": args.num_steps_per_env,
    "kl_mode": args.kl_mode,
    "init_from": args.init_from,
    "prior_rollout_fraction": args.prior_rollout_fraction,
    "kl_schedule": {
      "start_kl": args.start_kl,
      "end_kl": args.end_kl,
      "warmup_iters": args.warmup_iters,
      "anneal_iters": args.anneal_iters,
    },
    "episode_length_s": env_cfg.episode_length_s,
    "decimation": env_cfg.decimation,
    "motion_dir": env_cfg.commands["motion"].motion_file,
    "observation_dims": {
      "student": runner.num_student_obs,
      "teacher": runner.num_teacher_obs,
      "encoder_single_frame": runner.num_encoder_obs,
      "prior_single_frame": runner.num_prior_obs,
      "encoder_history_length": runner.encoder_history_length,
      "prior_history_length": runner.prior_history_length,
      "latent": runner.latent_dim,
      "actions": runner.num_actions,
    },
  }
  (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n")
  print(f"[INFO] Logging to {run_dir}")
  iterations = 4 if args.smoke else args.max_iterations
  runner.learn(num_learning_iterations=iterations)
  env.close()


if __name__ == "__main__":
  main()

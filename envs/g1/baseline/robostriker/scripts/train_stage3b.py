"""Train Stage3b latent-residual combat policy against a frozen self-play opponent.

This mirrors the effective upstream self-play loop: initialize both sides from a
Stage3a warmup checkpoint, train the ego side, and periodically copy the current
ego actor into the frozen opponent. It does not implement LS-NFSP or population
averaging.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mjlab_combat import make_g1_combat_env
from mjlab_robostriker.stage3.amp import AMPCfg
from mjlab_robostriker.stage3.rewards import Stage3RewardCfg
from mjlab_robostriker.stage3.runner import Stage3PPOCfg, Stage3aCombatRunner


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--warmup-checkpoint", type=str, required=True, help="Stage3a warmup checkpoint used to initialize ego and opponent")
  parser.add_argument("--stage2-checkpoint", type=str, default="", help="Optional override; by default read from the warmup checkpoint")
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--max-iterations", type=int, default=5000, help="Number of additional iterations after the warmup checkpoint")
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--run-name", type=str, default="")
  parser.add_argument("--train-side", choices=("robot_a", "robot_b"), default="robot_a")
  parser.add_argument("--num-steps-per-env", type=int, default=24)
  parser.add_argument("--save-interval", type=int, default=100)
  parser.add_argument("--switch-interval", type=int, default=500, help="Copy ego actor into frozen opponent every N iterations")
  parser.add_argument("--learning-rate", type=float, default=1.0e-3)
  parser.add_argument("--terminal-win-bonus", type=float, default=5.0)
  parser.add_argument("--terminal-loss-penalty", type=float, default=5.0)
  parser.add_argument("--latent-l2-weight", type=float, default=0.0)
  parser.add_argument("--prior-base-mode", choices=("raw", "unit"), default="raw")
  parser.add_argument("--residual-scale", type=float, default=1.0)
  parser.add_argument("--init-noise-std", type=float, default=1.0)
  parser.add_argument("--no-amp", action="store_true", help="Disable AMP discriminator reward/style regularization")
  parser.add_argument(
    "--amp-motion-dir",
    type=str,
    default=str(Path(__file__).resolve().parents[3] / "baseline" / "data" / "robostriker" / "motions_mjcf" / "boxing_20251226"),
  )
  parser.add_argument("--amp-max-clips", type=int, default=0, help="Debug only; 0 loads all converted clips")
  parser.add_argument("--amp-reward-schedule-epoch", type=int, default=400)
  parser.add_argument("--amp-task-reward-w-initial", type=float, default=0.0)
  parser.add_argument("--amp-disc-reward-w-initial", type=float, default=1.0)
  parser.add_argument("--amp-task-reward-w-final", type=float, default=0.8)
  parser.add_argument("--amp-disc-reward-w-final", type=float, default=0.2)
  parser.add_argument("--amp-batch-size", type=int, default=512)
  parser.add_argument("--amp-disc-reward-scale", type=float, default=0.1)
  parser.add_argument(
    "--log-root",
    type=str,
    default=str(Path(__file__).parents[1] / "runs" / "stage3b"),
  )
  parser.add_argument("--smoke", action="store_true")
  args = parser.parse_args()

  warmup_ckpt = torch.load(args.warmup_checkpoint, map_location="cpu", weights_only=False)
  stage2_checkpoint = args.stage2_checkpoint or str(warmup_ckpt["stage2_checkpoint"])
  if not Path(stage2_checkpoint).exists():
    raise FileNotFoundError(f"Stage2 checkpoint does not exist: {stage2_checkpoint}")

  num_envs = 16 if args.smoke else args.num_envs
  max_iterations = 4 if args.smoke else args.max_iterations
  num_steps = 8 if args.smoke else args.num_steps_per_env
  save_interval = 2 if args.smoke else args.save_interval
  switch_interval = 2 if args.smoke else args.switch_interval

  env = make_g1_combat_env(
    num_envs=num_envs,
    device=args.device,
    seed=args.seed,
    auto_reset=False,
  )
  timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = Path(args.log_root).resolve() / "robostriker_stage3b" / (
    timestamp + (f"_{args.run_name}" if args.run_name else "")
  )
  run_dir.mkdir(parents=True, exist_ok=True)

  ppo_cfg = Stage3PPOCfg(num_steps_per_env=num_steps, learning_rate=args.learning_rate)
  reward_cfg = Stage3RewardCfg(
    terminal_win_bonus=args.terminal_win_bonus,
    terminal_loss_penalty=args.terminal_loss_penalty,
    latent_l2_weight=args.latent_l2_weight,
  )
  amp_cfg = None
  amp_motion_dir = None
  if not args.no_amp:
    amp_cfg = AMPCfg(
      reward_schedule_epoch=args.amp_reward_schedule_epoch,
      task_reward_w_initial=args.amp_task_reward_w_initial,
      disc_reward_w_initial=args.amp_disc_reward_w_initial,
      task_reward_w_final=args.amp_task_reward_w_final,
      disc_reward_w_final=args.amp_disc_reward_w_final,
      amp_batch_size=args.amp_batch_size,
      disc_reward_scale=args.amp_disc_reward_scale,
      motion_max_clips=args.amp_max_clips if args.amp_max_clips > 0 else None,
    )
    amp_motion_dir = args.amp_motion_dir
  runner = Stage3aCombatRunner(
    env=env,
    stage2_checkpoint=stage2_checkpoint,
    log_dir=run_dir,
    device=args.device,
    train_side=args.train_side,
    opponent_mode="selfplay",
    seed=args.seed,
    ppo_cfg=ppo_cfg,
    reward_cfg=reward_cfg,
    amp_cfg=amp_cfg,
    amp_motion_dir=amp_motion_dir,
    save_interval=save_interval,
    init_checkpoint=args.warmup_checkpoint,
    selfplay_sync_interval=switch_interval,
    prior_base_mode=args.prior_base_mode,
    residual_scale=args.residual_scale,
    init_noise_std=args.init_noise_std,
  )
  runner.write_metadata(
    {
      "timestamp": timestamp,
      "device": args.device,
      "smoke": args.smoke,
      "max_additional_iterations": max_iterations,
      "warmup_checkpoint": args.warmup_checkpoint,
      "warmup_iteration": warmup_ckpt.get("iter"),
      "selfplay_mode": "frozen_mirror_sync",
      "switch_interval": switch_interval,
      "env_auto_reset": env.cfg.auto_reset,
      "episode_length_s": env.cfg.episode_length_s,
      "decimation": env.cfg.decimation,
    }
  )
  print(f"[INFO] Logging to {run_dir}")
  try:
    runner.learn(num_learning_iterations=max_iterations)
  finally:
    runner.writer.close()
    env.close()

  summary = {
    "run_dir": str(run_dir),
    "final_checkpoint": str(run_dir / f"model_{runner.current_learning_iteration}.pt"),
    "additional_iterations_completed": runner.current_learning_iteration - int(warmup_ckpt.get("iter", -1)),
    "final_iteration": runner.current_learning_iteration,
    "tot_timesteps": runner.tot_timesteps,
    "tot_time_s": runner.tot_time,
  }
  (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()

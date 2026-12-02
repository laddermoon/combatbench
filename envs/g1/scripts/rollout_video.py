"""Run one G1 combat round with a zero/random policy and record an MP4."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio
import torch

from mjlab_combat import make_g1_combat_env
from mjlab_combat.terminations import (
  FINISH_KO,
  FINISH_TIMEOUT,
  WINNER_DRAW,
  WINNER_ROBOT_A,
  WINNER_ROBOT_B,
)

FINISH_LABELS = {0: "none", FINISH_KO: "ko", FINISH_TIMEOUT: "timeout"}
WINNER_LABELS = {
  -1: "ongoing",
  WINNER_DRAW: "draw",
  WINNER_ROBOT_A: "robot_a",
  WINNER_ROBOT_B: "robot_b",
}


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", choices=("zero", "random"), default="zero")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", type=Path, default=None)
  parser.add_argument("--max-steps", type=int, default=1500)
  parser.add_argument("--frame-skip", type=int, default=1, help="record every N control steps")
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  return parser.parse_args()


def make_action(policy: str, step: int, device: str, generator: torch.Generator) -> torch.Tensor:
  if policy == "zero":
    return torch.zeros((1, 58), device=device)
  return torch.rand((1, 58), device=device, generator=generator) * 2.0 - 1.0


def main() -> None:
  args = parse_args()
  if args.out is None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    args.out = Path("runs") / f"rollout_{args.policy}_seed{args.seed}_{stamp}"
  args.out.mkdir(parents=True, exist_ok=True)
  video_path = args.out / "round.mp4"
  meta_path = args.out / "round_summary.json"

  env = make_g1_combat_env(
    num_envs=1,
    device=args.device,
    seed=args.seed,
    render_mode="rgb_array",
    auto_reset=False,
    viewer_width=args.width,
    viewer_height=args.height,
  )
  generator = torch.Generator(device=args.device)
  generator.manual_seed(args.seed)

  obs, _ = env.reset()
  frames_written = 0
  steps = 0
  terminal = False
  truncated = False
  combat = {}
  reward_sum = 0.0
  start = time.time()

  fps = int(round((1.0 / env.step_dt) / args.frame_skip))
  with imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8) as writer:
    frame = env.render()
    if frame is not None:
      writer.append_data(frame)
      frames_written += 1
    for step in range(args.max_steps):
      action = make_action(args.policy, step, args.device, generator)
      obs, reward, terminated, time_out, extras = env.step(action)
      steps += 1
      reward_sum += float(reward[0].item())
      combat = extras.get("combat", combat)
      if step % args.frame_skip == 0:
        frame = env.render()
        if frame is not None:
          writer.append_data(frame)
          frames_written += 1
      terminal = bool(terminated[0].item())
      truncated = bool(time_out[0].item())
      if terminal or truncated:
        break

  elapsed = time.time() - start
  damage = env.scene["combat_damage"]
  finish_code = int(combat.get("finish_reason_code", torch.zeros(1, dtype=torch.int64))[0].item())
  winner_code = int(combat.get("winner_code", torch.full((1,), -1, dtype=torch.int64))[0].item())
  summary = {
    "policy": args.policy,
    "seed": args.seed,
    "steps": steps,
    "sim_time_s": steps * env.step_dt,
    "terminated": terminal,
    "time_out": truncated,
    "finish_reason": FINISH_LABELS.get(finish_code, str(finish_code)),
    "winner": WINNER_LABELS.get(winner_code, str(winner_code)),
    "hp_a": float(damage.hp_a[0].item()),
    "hp_b": float(damage.hp_b[0].item()),
    "damage_taken_a": float(damage.damage_taken_a_total[0].item()),
    "damage_taken_b": float(damage.damage_taken_b_total[0].item()),
    "hit_count_taken_a": float(damage.hit_count_taken_a_total[0].item()),
    "hit_count_taken_b": float(damage.hit_count_taken_b_total[0].item()),
    "reward_sum_a_centric": reward_sum,
    "obs_shapes": {k: list(v.shape) for k, v in obs.items()},
    "all_obs_finite": {k: bool(torch.isfinite(v).all().item()) for k, v in obs.items()},
    "frames_written": frames_written,
    "video_fps": fps,
    "video_path": str(video_path),
    "wall_time_s": elapsed,
    "env_steps_per_s": steps / elapsed if elapsed > 0 else None,
  }
  meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(summary, indent=2, ensure_ascii=False))
  env.close()


if __name__ == "__main__":
  main()

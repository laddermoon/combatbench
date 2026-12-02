"""Record a short single-robot skill-environment demo rollout."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio
import torch

from mjlab_combat.policies import RandomPolicy, ScriptedPunchPolicy, ZeroPolicy
from mjlab_skill import make_g1_skill_env


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=41)
  parser.add_argument("--steps", type=int, default=150)
  parser.add_argument("--policy", choices=("zero", "random", "punch"), default="punch")
  parser.add_argument("--out", type=Path, default=Path("runs/skill_demo"))
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--frame-skip", type=int, default=1)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  env = make_g1_skill_env(
    num_envs=1,
    device=args.device,
    seed=args.seed,
    render_mode="rgb_array",
    auto_reset=False,
    viewer_width=args.width,
    viewer_height=args.height,
  )
  if args.policy == "zero":
    policy = ZeroPolicy()
  elif args.policy == "random":
    policy = RandomPolicy(low=-0.5, high=0.5, seed=args.seed)
  else:
    policy = ScriptedPunchPolicy(period_steps=120, repeat=True)
  policy.reset(args.seed)

  video_path = args.out / "skill_demo.mp4"
  fps = int(round((1.0 / env.step_dt) / args.frame_skip))
  writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)
  obs, _ = env.reset()
  frame = env.render()
  frames_written = 0
  if frame is not None:
    writer.append_data(frame)
    frames_written += 1

  finite = bool(torch.isfinite(obs["actor"]).all().item())
  start = time.time()
  steps = 0
  reward_sum = 0.0
  for step in range(args.steps):
    action_np, _ = policy.act(obs["actor"][0].detach().cpu().numpy())
    action = torch.as_tensor(action_np, device=env.device, dtype=torch.float32).reshape(1, 29)
    obs, reward, terminated, time_out, extras = env.step(action)
    steps += 1
    reward_sum += float(reward[0].item())
    finite &= bool(torch.isfinite(obs["actor"]).all().item())
    if args.frame_skip == 1 or step % args.frame_skip == 0:
      frame = env.render()
      if frame is not None:
        writer.append_data(frame)
        frames_written += 1
    if bool((terminated | time_out)[0].item()):
      break
  elapsed = time.time() - start
  writer.close()

  result = {
    "policy": args.policy,
    "steps": steps,
    "sim_time_s": steps * env.step_dt,
    "reward_sum": reward_sum,
    "all_obs_finite": finite,
    "video_path": str(video_path),
    "frames_written": frames_written,
    "fps": fps,
    "wall_time_s": elapsed,
    "env_steps_per_s_with_rendering": steps / elapsed,
  }
  env.close()
  (args.out / "skill_demo_result.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()

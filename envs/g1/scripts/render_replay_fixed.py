"""Render a G1 combat replay with the neutral fixed debug camera.

This script is intentionally part of the open/basic visualization path. It is
a validation and debugging tool, not the platform broadcast renderer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio

from mjlab_combat.env import make_g1_combat_env
from mjlab_combat.replay import load_replay, write_replay_state_to_env


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--replay", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--stride", type=int, default=1, help="render every Nth replay state")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if args.stride < 1:
    raise ValueError("--stride must be positive")
  arrays, meta = load_replay(args.replay)
  num_states = int(arrays["root_pose_a"].shape[0])
  frame_indices = list(range(0, num_states, args.stride))

  env = make_g1_combat_env(
    num_envs=1,
    device=args.device,
    seed=0,
    render_mode="rgb_array",
    auto_reset=False,
    viewer_width=args.width,
    viewer_height=args.height,
  )
  try:
    env.reset(seed=int(meta.get("env_seed", 0)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fps = max(1, int(round((1.0 / env.step_dt) / args.stride)))
    with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=8) as writer:
      for idx in frame_indices:
        write_replay_state_to_env(env, arrays, idx)
        frame = env.render()
        if frame is None:
          raise RuntimeError("env.render() returned None")
        writer.append_data(frame)
  finally:
    env.close()

  summary = {
    "replay": str(args.replay),
    "out": str(args.out),
    "states": num_states,
    "frames_written": len(frame_indices),
    "stride": args.stride,
    "fps": fps,
    "finish_reason": meta.get("finish_reason"),
    "winner": meta.get("winner"),
  }
  print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()

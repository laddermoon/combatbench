from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from locomotioncontrol.harness.combat_runner import make_env, run_controller_round
from locomotioncontrol.harness.factory import make_controller, make_tactics


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--controller-a", default="c0")
  p.add_argument("--controller-b", default="c0")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--steps", type=int, default=200)
  p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "smoke")
  p.add_argument("--video", action="store_true")
  args = p.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  env = make_env(args.seed, args.device, video=args.video)
  controller_a = make_controller(args.controller_a, env, args.device, seed=args.seed)
  controller_b = make_controller(args.controller_b, env, args.device, seed=args.seed + 1)
  tactic_a, tactic_b = make_tactics(Path(__file__).resolve().parents[1] / "configs" / "primitives.yaml", args.device)
  result = run_controller_round(
    controller_a,
    controller_b,
    tactic_a,
    tactic_b,
    seed=args.seed,
    device=args.device,
    max_steps=args.steps,
    video_path=args.out / "round.mp4" if args.video else None,
    replay_path=args.out / "round_replay.npz",
    env=env,
  )
  result.write_json(args.out / "round_result.json")
  print(result)
  env.close()


if __name__ == "__main__":
  main()

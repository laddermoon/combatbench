"""Evaluate one G1 combat round through the external-policy adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.evaluation import place_robots_face_to_face, run_g1_combat_round
from mjlab_combat.policies import RandomPolicy, ScriptedPunchPolicy, ZeroPolicy


def make_policy(name: str, seed: int):
  if name == "zero":
    return ZeroPolicy()
  if name == "random":
    return RandomPolicy(seed=seed)
  if name == "scripted_punch":
    return ScriptedPunchPolicy()
  raise ValueError(f"unknown policy {name!r}")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy-a", choices=("zero", "random", "scripted_punch"), default="zero")
  parser.add_argument("--policy-b", choices=("zero", "random", "scripted_punch"), default="zero")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", type=Path, default=Path("runs/evaluate_round"))
  parser.add_argument("--max-steps", type=int, default=1500)
  parser.add_argument("--video", action="store_true")
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--action-clip", type=float, default=None)
  parser.add_argument(
    "--separation",
    type=float,
    default=None,
    help="validation-only close-placement fixture; omit for standard rounds",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  hook = None
  if args.separation is not None:
    hook = lambda env: place_robots_face_to_face(env, args.separation)
  result = run_g1_combat_round(
    make_policy(args.policy_a, args.seed),
    make_policy(args.policy_b, args.seed + 1),
    seed=args.seed,
    device=args.device,
    video_path=args.out / "round.mp4" if args.video else None,
    width=args.width,
    height=args.height,
    max_steps=args.max_steps,
    action_clip=args.action_clip,
    record_trace=True,
    post_reset_hook=hook,
  )
  data = result.to_json_dict()
  trace = data.pop("trace", None)
  (args.out / "round_result.json").write_text(
    json.dumps(data, indent=2, ensure_ascii=False) + "\n"
  )
  if trace is not None:
    (args.out / "round_trace.json").write_text(
      json.dumps(trace, indent=2, ensure_ascii=False) + "\n"
    )
  print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()

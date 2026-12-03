"""Run a multi-round G1 combat match between two submissions."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.match_runner import G1MatchRunner
from mjlab_combat.submission import load_submission


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--submission-a", required=True)
  parser.add_argument("--submission-b", required=True)
  parser.add_argument("--seed", type=int, default=None)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", type=Path, default=Path("runs/g1_match"))
  parser.add_argument("--total-rounds", type=int, default=6)
  parser.add_argument("--initial-health", type=float, default=100.0)
  parser.add_argument("--max-steps-per-round", type=int, default=1500)
  parser.add_argument("--video", action="store_true", help="write neutral fixed-camera debug videos")
  parser.add_argument("--replay", action="store_true", help="write one versioned kinematic replay npz per round")
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  with ExitStack() as stack:
    loaded_a = stack.enter_context(load_submission(args.submission_a))
    loaded_b = stack.enter_context(load_submission(args.submission_b))
    runner = stack.enter_context(G1MatchRunner(
      total_rounds=args.total_rounds,
      initial_health=args.initial_health,
      device=args.device,
      viewer_width=args.width,
      viewer_height=args.height,
      verbose=True,
    ))
    result = runner.run(
      loaded_a.policy,
      loaded_b.policy,
      seed=args.seed,
      video_dir=args.out / "videos" if args.video else None,
      replay_dir=args.out / "replays" if args.replay else None,
      max_steps_per_round=args.max_steps_per_round,
    )
  output = args.out / "match_result.json"
  result.save(output)
  print(f"Result saved to {output}")


if __name__ == "__main__":
  main()

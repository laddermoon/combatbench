"""Run one G1 combat round between two submission zip/directories."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.round_runner import G1RoundRunner
from mjlab_combat.submission import load_submission


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--submission-a", required=True, help="submission zip or extracted directory")
  parser.add_argument("--submission-b", required=True, help="submission zip or extracted directory")
  parser.add_argument("--seed", type=int, default=None)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", type=Path, default=Path("runs/g1_round"))
  parser.add_argument("--video", action="store_true", help="write neutral fixed-camera debug video")
  parser.add_argument("--replay", action="store_true", help="write versioned kinematic replay npz")
  parser.add_argument("--max-steps", type=int, default=1500)
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--initial-hp-a", type=float, default=100.0)
  parser.add_argument("--initial-hp-b", type=float, default=100.0)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  with ExitStack() as stack:
    loaded_a = stack.enter_context(load_submission(args.submission_a))
    loaded_b = stack.enter_context(load_submission(args.submission_b))
    runner = stack.enter_context(G1RoundRunner(
      device=args.device,
      viewer_width=args.width,
      viewer_height=args.height,
    ))
    result = runner.run(
      loaded_a.policy,
      loaded_b.policy,
      seed=args.seed,
      initial_hp_a=args.initial_hp_a,
      initial_hp_b=args.initial_hp_b,
      max_steps=args.max_steps,
      video_path=args.out / "round.mp4" if args.video else None,
      replay_path=args.out / "round_replay.npz" if args.replay else None,
      record_trace=True,
      seed_policies=True,
    )

  data = result.to_json_dict()
  trace = data.pop("trace", None)
  (args.out / "round_result.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
  if trace is not None:
    (args.out / "round_trace.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()

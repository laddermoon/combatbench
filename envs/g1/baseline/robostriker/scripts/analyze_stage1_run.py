"""Extract key TensorBoard scalar series from a Stage1 run into JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-dir", type=str, required=True)
  parser.add_argument("--output", type=str, default="")
  args = parser.parse_args()
  run_dir = Path(args.run_dir)
  event_files = sorted(run_dir.glob("events.out.tfevents.*"))
  if not event_files:
    raise FileNotFoundError(f"No TensorBoard event files in {run_dir}")
  acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
  acc.Reload()
  tags = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/motion/error_anchor_pos",
    "Metrics/motion/error_anchor_rot",
    "Metrics/motion/error_body_pos",
    "Metrics/motion/error_body_rot",
    "Metrics/motion/error_body_lin_vel",
    "Metrics/motion/error_body_ang_vel",
    "Metrics/motion/error_joint_pos",
    "Metrics/motion/error_joint_vel",
    "Episode_Reward/motion_global_root_pos",
    "Episode_Reward/motion_body_pos",
    "Episode_Reward/undesired_contacts",
    "Episode_Termination/time_out",
    "Episode_Termination/ee_body_pos",
  ]
  available = set(acc.Tags().get("scalars", []))
  series = {}
  for tag in tags:
    if tag not in available:
      continue
    events = acc.Scalars(tag)
    series[tag] = {
      "steps": [e.step for e in events],
      "values": [e.value for e in events],
      "first": events[0].value if events else None,
      "last": events[-1].value if events else None,
      "min": min((e.value for e in events), default=None),
      "max": max((e.value for e in events), default=None),
    }
  result = {
    "run_dir": str(run_dir),
    "event_files": [str(p) for p in event_files],
    "available_scalar_tags": sorted(available),
    "series": series,
  }
  output = Path(args.output) if args.output else run_dir / "tensorboard_summary.json"
  output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps({k: v for k, v in result.items() if k != "available_scalar_tags"}, indent=2))


if __name__ == "__main__":
  main()

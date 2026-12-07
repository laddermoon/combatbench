from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from locomotioncontrol.harness.admission import evaluate_tracking_clip
from locomotioncontrol.harness.factory import make_controller
from locomotioncontrol.harness.motion import load_motion_clip
from locomotioncontrol.harness.paths import ROBOSTRIKER_MOTIONS

DEFAULT_CLIPS = (
  "kangning-001",
  "kangning-002",
  "kangning-003",
  "kangning-004",
  "kangning-005",
  "kangning-006",
  "kangning-007",
  "kangning-013",
  "kangning-010",
  "kangning-011",
)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--controller", default="c0")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--clips", nargs="*", default=list(DEFAULT_CLIPS))
  p.add_argument("--max-clips", type=int, default=None)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--video", action="store_true")
  args = p.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  clips = args.clips[: args.max_clips] if args.max_clips else args.clips
  rows = []
  env = None
  try:
    from locomotioncontrol.harness.combat_runner import make_env

    env = make_env(args.seed, args.device, video=args.video)
    controller = make_controller(args.controller, env, args.device, seed=args.seed)
    for clip_name in clips:
      clip = load_motion_clip(ROBOSTRIKER_MOTIONS / f"{clip_name}.npz", args.device)
      video = args.out / "videos" / f"{clip_name}.mp4" if args.video else None
      row = evaluate_tracking_clip(
        controller,
        clip,
        seed=args.seed,
        device=args.device,
        video_path=video,
        env=env,
      )
      rows.append(row)
      row.write_json(args.out / "clips" / f"{clip_name}.json")
      print(json.dumps(asdict(row), ensure_ascii=False), flush=True)
  finally:
    if env is not None:
      env.close()
  summary = {
    "controller": args.controller,
    "seed": args.seed,
    "clips": [asdict(x) for x in rows],
    "clip_count": len(rows),
    "success_count": sum(x.success for x in rows),
    "mean_completion": sum(x.completion for x in rows) / len(rows) if rows else 0.0,
    "min_completion": min((x.completion for x in rows), default=0.0),
    "passes_completion_gate": bool(rows) and (sum(x.completion for x in rows) / len(rows)) >= 0.8,
  }
  (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
  print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "clips"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
  main()

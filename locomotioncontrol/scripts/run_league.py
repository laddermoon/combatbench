from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from locomotioncontrol.harness.league import run_league


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--controllers", nargs="+", default=["c0", "c1", "cweak"])
  p.add_argument("--rounds", type=int, default=20)
  p.add_argument("--seed", type=int, default=20261207)
  p.add_argument("--devices", nargs="+", default=["cuda:0"])
  p.add_argument("--max-steps", type=int, default=1500)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--sequential", action="store_true")
  p.add_argument("--round-offset", type=int, default=0)
  p.add_argument("--append", action="store_true")
  p.add_argument("--cross-only", action="store_true", help="skip self-play pairs; use only for extension batches after required self-play reference rounds exist")
  args = p.parse_args()
  summary = run_league(
    args.controllers,
    rounds=args.rounds,
    seed_entropy=args.seed,
    out=args.out,
    primitives=Path(__file__).resolve().parents[1] / "configs" / "primitives.yaml",
    devices=args.devices,
    max_steps=args.max_steps,
    parallel=not args.sequential,
    round_offset=args.round_offset,
    append=args.append,
    include_self=not args.cross_only,
  )
  print(json.dumps({"round_count": summary["round_count"], "strengths": summary["stats"]["strengths"], "ci95": summary["stats"]["ci95"]}, indent=2))


if __name__ == "__main__":
  main()

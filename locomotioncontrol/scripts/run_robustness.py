from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from locomotioncontrol.harness.robustness import run_robustness

p = argparse.ArgumentParser()
p.add_argument("--controller", required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--quick", action="store_true")
args = p.parse_args()
summary = run_robustness(args.controller, args.out, args.device, args.seed, args.quick)
print(json.dumps({"controller": args.controller, "T1": summary["results"]["T1"]["max_reliable_impulse_ns"], "T2": summary["results"]["T2"]["mean_damage"], "T3": summary["results"]["T3"]["mean_return_time_s"], "T4": summary["results"]["T4"]["hit_rate"]}, indent=2))

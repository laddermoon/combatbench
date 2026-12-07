from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from locomotioncontrol.harness.robustness import t4_target_test

p = argparse.ArgumentParser()
p.add_argument("--controller", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
out = ROOT / "locomotioncontrol" / "runs" / f"robustness_{args.controller}"
r = t4_target_test(args.controller, out, args.device, args.seed, trials=5)
summary_path = out / "summary.json"
summary = json.loads(summary_path.read_text())
summary["results"]["T4"] = r
summary_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"controller": args.controller, "hit_rate": r["hit_rate"], "mean_damage": r["mean_damage"], "hand_speed": r["mean_first_hit_wrist_speed_m_s"]}, indent=2))

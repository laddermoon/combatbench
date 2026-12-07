from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from locomotioncontrol.harness.stats import bootstrap_bradley_terry

CANONICAL = {"c0": "C0", "c1": "C1", "cweak": "C-weak"}


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("league_dir", type=Path)
  p.add_argument("--bootstrap", type=int, default=1000)
  args = p.parse_args()
  rows = []
  for path in sorted(args.league_dir.glob("pair_*/rounds/round_*.json")):
    rows.append(json.loads(path.read_text()))
  if not rows:
    raise FileNotFoundError(f"no round json files under {args.league_dir}")
  kinds = sorted({r["kind_x"] for r in rows} | {r["kind_y"] for r in rows})
  players = [CANONICAL.get(k, k) for k in kinds]
  # Preserve the harness/report player order where present.
  order = ["C0", "C1", "C-weak"]
  players = [p for p in order if p in players] + [p for p in players if p not in order]
  seed = 0
  summary_path = args.league_dir / "summary.json"
  summary = {}
  if summary_path.exists():
    summary = json.loads(summary_path.read_text())
    seed = int(summary.get("seed_entropy", 0))
  stats = bootstrap_bradley_terry(rows, players, bootstrap=args.bootstrap, seed=seed)
  summary.update({
    "kinds": summary.get("kinds", kinds),
    "round_count": len(rows),
    "stats": stats,
    "rounds": rows,
  })
  pair_counts = {}
  for row in rows:
    key = (row["kind_x"], row["kind_y"])
    pair_counts[key] = pair_counts.get(key, 0) + 1
  cross_counts = [v for k, v in pair_counts.items() if k[0] != k[1]]
  summary["rounds_per_pair"] = max(cross_counts or pair_counts.values(), default=0)
  summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps({"league": str(args.league_dir), "round_count": len(rows), "strengths": stats["strengths"], "ci95": stats["ci95"]}, indent=2))


if __name__ == "__main__":
  main()

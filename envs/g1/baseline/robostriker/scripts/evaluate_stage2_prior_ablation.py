"""Evaluate Stage2 prior/encoder rollout stability across multiple motion clips."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_MOTIONS = [
  "/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-001.npz",
  "/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-041.npz",
  "/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-046.npz",
]

CASES = [
  ("prior_noterm", "prior-mean", True),
  ("prior_normalterm", "prior-mean", False),
  ("encoder_noterm", "encoder", True),
]


def _mean(values: list[float]) -> float:
  return sum(values) / len(values) if values else float("nan")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--out-root", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--motion-file", action="append", default=[])
  args = parser.parse_args()

  script_dir = Path(__file__).resolve().parent
  g1_root = script_dir.parents[2]
  python = g1_root / ".venv" / "bin" / "python"
  rollout_script = script_dir / "rollout_stage2_video.py"
  out_root = Path(args.out_root).resolve()
  out_root.mkdir(parents=True, exist_ok=True)
  motions = args.motion_file or DEFAULT_MOTIONS

  records = []
  failures = []
  for motion in motions:
    motion_name = Path(motion).stem
    for case_name, latent_mode, disable_term in CASES:
      case_out = out_root / motion_name / case_name
      case_out.mkdir(parents=True, exist_ok=True)
      cmd = [
        str(python),
        str(rollout_script),
        "--checkpoint", args.checkpoint,
        "--steps", str(args.steps),
        "--seed", str(args.seed),
        "--device", args.device,
        "--motion-file", motion,
        "--latent-mode", latent_mode,
        "--out", str(case_out),
      ]
      if disable_term:
        cmd.append("--disable-tracking-terminations")
      env = os.environ.copy()
      env["PYTHONPATH"] = str(g1_root)
      with open(case_out / "rollout.log", "w") as log:
        proc = subprocess.run(cmd, cwd=g1_root, env=env, stdout=log, stderr=subprocess.STDOUT)
      result_path = case_out / "stage2_rollout_result.json"
      if proc.returncode != 0 or not result_path.exists():
        failures.append({"motion": motion, "case": case_name, "returncode": proc.returncode, "out": str(case_out)})
        continue
      result = json.loads(result_path.read_text())
      result["case"] = case_name
      result["motion_name"] = motion_name
      records.append(result)

  summary: dict[str, object] = {
    "checkpoint": args.checkpoint,
    "out_root": str(out_root),
    "steps": args.steps,
    "seed": args.seed,
    "motions": motions,
    "num_records": len(records),
    "failures": failures,
    "cases": {},
    "records": records,
  }
  for case_name, _, _ in CASES:
    rows = [r for r in records if r["case"] == case_name]
    if not rows:
      continue
    summary["cases"][case_name] = {
      "mean_reward_sum": _mean([float(r["reward_sum"]) for r in rows]),
      "mean_anchor_pos_error": _mean([float(r["anchor_pos_error"]["mean"]) for r in rows]),
      "max_anchor_pos_error": max(float(r["anchor_pos_error"]["max"]) for r in rows),
      "mean_base_height": _mean([float(r["base_height"]["mean"]) for r in rows]),
      "min_base_height": min(float(r["base_height"]["min"]) for r in rows),
      "mean_root_uprightness": _mean([float(r["root_uprightness"]["mean"]) for r in rows]),
      "min_root_uprightness": min(float(r["root_uprightness"]["min"]) for r in rows),
      "mean_terminated_count": _mean([float(r["terminated_count"]) for r in rows]),
      "videos": [str(r["video_path"]) for r in rows],
    }
  summary_path = out_root / "stage2_prior_ablation_summary.json"
  summary_path.write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
  if failures:
    sys.exit(2)


if __name__ == "__main__":
  main()

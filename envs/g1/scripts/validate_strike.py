"""Validate action-driven strike damage in a controlled close-range fixture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.evaluation import place_robots_face_to_face, run_g1_combat_round
from mjlab_combat.policies import ScriptedPunchPolicy, ZeroPolicy


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=32)
  parser.add_argument("--separation", type=float, default=0.65)
  parser.add_argument("--steps", type=int, default=100)
  parser.add_argument("--min-damage", type=float, default=0.01)
  parser.add_argument("--out", type=Path, default=Path("runs/validate_strike"))
  parser.add_argument("--video", action="store_true")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  hook = lambda env: place_robots_face_to_face(env, args.separation)

  strike = run_g1_combat_round(
    ScriptedPunchPolicy(),
    ZeroPolicy(),
    seed=args.seed,
    device=args.device,
    video_path=args.out / "strike.mp4" if args.video else None,
    max_steps=args.steps,
    record_trace=True,
    post_reset_hook=hook,
  )
  control = run_g1_combat_round(
    ZeroPolicy(),
    ZeroPolicy(),
    seed=args.seed + 1,
    device=args.device,
    max_steps=args.steps,
    record_trace=True,
    post_reset_hook=hook,
  )

  trace = strike.trace
  assert trace is not None
  damage_steps = trace["damage_taken_b_step"]
  first_damage_step = next((i + 1 for i, v in enumerate(damage_steps) if v > 0.0), None)
  result = {
    "separation_m": args.separation,
    "steps": args.steps,
    "strike_damage_taken_b": strike.damage_taken_b,
    "strike_damage_taken_a": strike.damage_taken_a,
    "strike_hp_a": strike.hp_a,
    "strike_hp_b": strike.hp_b,
    "strike_hit_count_taken_b": strike.hit_count_taken_b,
    "strike_first_damage_step": first_damage_step,
    "strike_max_step_damage_b": max(damage_steps),
    "strike_reward_sum_a_centric": strike.reward_sum_a_centric,
    "strike_obs_finite": strike.all_obs_finite,
    "zero_control_damage_taken_b": control.damage_taken_b,
    "zero_control_damage_taken_a": control.damage_taken_a,
    "video_path": strike.video_path,
  }

  assert strike.all_obs_finite
  assert strike.damage_taken_b >= args.min_damage
  assert strike.hit_count_taken_b > 0.0
  assert first_damage_step is not None
  assert max(damage_steps) > 0.0
  assert strike.reward_sum_a_centric > 0.0
  result["validation"] = "pass"

  out_path = args.out / "strike_validation.json"
  out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
  (args.out / "strike_round_summary.json").write_text(
    json.dumps(strike.to_json_dict(), indent=2, ensure_ascii=False) + "\n"
  )
  (args.out / "zero_control_summary.json").write_text(
    json.dumps(control.to_json_dict(), indent=2, ensure_ascii=False) + "\n"
  )
  print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()

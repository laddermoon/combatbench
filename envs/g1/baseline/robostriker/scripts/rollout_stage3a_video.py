"""Evaluate a trained Stage3a latent-residual checkpoint in the dual-G1 combat env."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mjlab_combat.evaluation import place_robots_face_to_face, run_g1_combat_round
from mjlab_combat.policies import RandomPolicy, ScriptedPunchPolicy, ZeroPolicy
from mjlab_robostriker.combat_policy import RoboStrikerCombatPolicy
from mjlab_robostriker.stage3.deploy import Stage3LatentResidual, load_stage3_combat_policy
from rollout_combat_autopilot import write_montage


def make_builtin_policy(name: str, seed: int):
  if name == "zero":
    return ZeroPolicy()
  if name == "random":
    return RandomPolicy(seed=seed)
  if name == "scripted_punch":
    return ScriptedPunchPolicy()
  raise ValueError(f"unknown opponent policy {name!r}")


def stats(vals: list[float]) -> dict[str, float]:
  arr = np.asarray(vals, dtype=np.float32)
  return {"min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean())} if len(arr) else {}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True, help="Stage3a checkpoint")
  parser.add_argument("--out", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0", help="combat env device")
  parser.add_argument("--policy-device", type=str, default="cpu", help="hierarchical policy device")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--max-steps", type=int, default=300)
  parser.add_argument("--self-side", choices=("robot_a", "robot_b"), default="robot_a")
  parser.add_argument("--opponent", choices=("zero", "random", "scripted_punch", "autopilot", "stage3"), default="autopilot")
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--frame-skip", type=int, default=1)
  parser.add_argument("--initial-separation", type=float, default=0.0)
  parser.add_argument("--no-video", action="store_true")
  args = parser.parse_args()

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  video_path = None if args.no_video else out / "stage3a_combat.mp4"

  ego_policy, ego_residual = load_stage3_combat_policy(args.checkpoint, device=args.policy_device, record_trace=True)
  if args.opponent == "stage3":
    opponent, _ = load_stage3_combat_policy(args.checkpoint, device=args.policy_device, record_trace=False)
  elif args.opponent == "autopilot":
    opponent = RoboStrikerCombatPolicy(ego_residual.stage2_checkpoint, device=args.policy_device)
  else:
    opponent = make_builtin_policy(args.opponent, args.seed + 101)

  if args.self_side == "robot_a":
    policy_a, policy_b = ego_policy, opponent
  else:
    policy_a, policy_b = opponent, ego_policy

  result = run_g1_combat_round(
    policy_a,
    policy_b,
    seed=args.seed,
    device=args.device,
    max_steps=args.max_steps,
    video_path=video_path,
    width=args.width,
    height=args.height,
    frame_skip=args.frame_skip,
    observation_format="numpy",
    record_trace=True,
    post_reset_hook=(lambda env: place_robots_face_to_face(env, args.initial_separation)) if args.initial_separation > 0 else None,
  )

  result_path = out / "round_result.json"
  result.write_json(result_path)
  lowlevel_trace = ego_policy.trace_dict()
  highlevel_trace = ego_residual.trace_dict()
  trace = {"lowlevel": lowlevel_trace, "highlevel": highlevel_trace}
  trace_path = out / "stage3a_policy_trace.json"
  trace_path.write_text(json.dumps(trace, indent=2) + "\n")

  montage_path = None
  if video_path is not None and video_path.exists():
    montage_path = out / "stage3a_combat_montage.png"
    write_montage(video_path, montage_path)

  summary = {
    "stage3_checkpoint": args.checkpoint,
    "stage2_checkpoint": ego_residual.stage2_checkpoint,
    "self_side": args.self_side,
    "opponent": args.opponent,
    "initial_separation": args.initial_separation,
    "seed": args.seed,
    "video_path": str(video_path) if video_path is not None else None,
    "montage_path": str(montage_path) if montage_path is not None else None,
    "round_result_path": str(result_path),
    "policy_trace_path": str(trace_path),
    "round": {
      "steps": result.steps,
      "sim_time_s": result.sim_time_s,
      "finish_reason": result.finish_reason,
      "winner": result.winner,
      "hp_a": result.hp_a,
      "hp_b": result.hp_b,
      "damage_taken_a": result.damage_taken_a,
      "damage_taken_b": result.damage_taken_b,
      "hit_count_taken_a": result.hit_count_taken_a,
      "hit_count_taken_b": result.hit_count_taken_b,
      "all_obs_finite": result.all_obs_finite,
    },
    "highlevel_trace": {key: stats(vals) for key, vals in highlevel_trace.items()},
    "lowlevel_trace": {
      "z_norm": stats(lowlevel_trace["z_norm"]),
      "z_mean_abs": stats(lowlevel_trace["z_mean_abs"]),
      "action_min": stats(lowlevel_trace["action_min"]),
      "action_max": stats(lowlevel_trace["action_max"]),
      "action_l2": stats(lowlevel_trace["action_l2"]),
    },
  }
  summary_path = out / "stage3a_combat_summary.json"
  summary_path.write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()

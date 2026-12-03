"""Evaluate the deployable Stage2 prior/decoder autopilot in the dual-G1 combat env."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from mjlab_combat.evaluation import place_robots_face_to_face, run_g1_combat_round
from mjlab_combat.policies import RandomPolicy, ScriptedPunchPolicy, ZeroPolicy
from mjlab_robostriker.combat_policy import RoboStrikerCombatPolicy


def make_builtin_policy(name: str, seed: int):
  if name == "zero":
    return ZeroPolicy()
  if name == "random":
    return RandomPolicy(seed=seed)
  if name == "scripted_punch":
    return ScriptedPunchPolicy()
  raise ValueError(f"unknown opponent policy {name!r}")


def write_montage(video_path: Path, out_path: Path, panels: int = 8) -> None:
  reader = imageio.get_reader(video_path)
  nframes = reader.count_frames()
  idxs = np.linspace(0, nframes - 1, panels).round().astype(int).tolist()
  thumb_w, thumb_h = 360, 203
  sheet = Image.new("RGB", (thumb_w * panels, thumb_h), (10, 10, 10))
  draw = ImageDraw.Draw(sheet)
  for j, idx in enumerate(idxs):
    frame = Image.fromarray(reader.get_data(int(idx))).resize((thumb_w, thumb_h))
    sheet.paste(frame, (j * thumb_w, 0))
    draw.text((j * thumb_w + 5, thumb_h - 16), f"f{idx}", fill=(255, 255, 255))
  sheet.save(out_path)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=str, required=True, help="Stage2 latent checkpoint")
  parser.add_argument("--out", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0", help="combat env device")
  parser.add_argument("--policy-device", type=str, default="cpu", help="hierarchical policy device")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--max-steps", type=int, default=1500)
  parser.add_argument("--self-side", choices=("robot_a", "robot_b"), default="robot_a")
  parser.add_argument("--opponent", choices=("zero", "random", "scripted_punch", "robostriker"), default="zero")
  parser.add_argument("--width", type=int, default=960)
  parser.add_argument("--height", type=int, default=540)
  parser.add_argument("--frame-skip", type=int, default=1)
  parser.add_argument("--initial-separation", type=float, default=0.0, help="Optional controlled-test face-to-face separation; 0 keeps standard spawn.")
  parser.add_argument("--no-video", action="store_true")
  args = parser.parse_args()

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  video_path = None if args.no_video else out / "combat_autopilot.mp4"

  robostriker = RoboStrikerCombatPolicy(args.checkpoint, device=args.policy_device)
  if args.opponent == "robostriker":
    opponent = RoboStrikerCombatPolicy(args.checkpoint, device=args.policy_device)
  else:
    opponent = make_builtin_policy(args.opponent, args.seed + 101)
  if args.self_side == "robot_a":
    policy_a, policy_b = robostriker, opponent
  else:
    policy_a, policy_b = opponent, robostriker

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
  trace = robostriker.trace_dict()
  trace_path = out / "robostriker_policy_trace.json"
  trace_path.write_text(json.dumps(trace, indent=2) + "\n")

  montage_path = None
  if video_path is not None and video_path.exists():
    montage_path = out / "combat_autopilot_montage.png"
    write_montage(video_path, montage_path)

  def stats(name: str) -> dict[str, float]:
    vals = np.asarray(trace[name], dtype=np.float32)
    return {"min": float(vals.min()), "max": float(vals.max()), "mean": float(vals.mean())} if len(vals) else {}

  summary = {
    "checkpoint": args.checkpoint,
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
    "policy_trace": {
      "z_norm": stats("z_norm"),
      "z_mean_abs": stats("z_mean_abs"),
      "action_min": stats("action_min"),
      "action_max": stats("action_max"),
      "action_l2": stats("action_l2"),
    },
  }
  summary_path = out / "combat_autopilot_summary.json"
  summary_path.write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()

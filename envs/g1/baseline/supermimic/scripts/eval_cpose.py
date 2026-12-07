"""Evaluate dense/CPose/shuffled/zero intent interfaces from one checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))


def load_actor(checkpoint: Path, device: str):
  from sm_port.cpose_policy import CPoseMotionActor
  from src.tasks.supermimic.models.policy import REFERENCE_SCHEMAS

  saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
  schema_to_dim = {schema: width for width, schema in REFERENCE_SCHEMAS.items()}
  reference_dim = saved["config"].get(
    "reference_dim", schema_to_dim[saved.get("reference_schema", "root_joint_73_v1")]
  )
  actor = CPoseMotionActor(
    saved["robot_metadata"]["default_q"],
    tuple(saved["config"]["actor_dims"]),
    saved["config"].get("relative_orientation", False),
    saved["config"].get("amp", "none"),
    reference_dim=reference_dim,
    input_normalization=saved["config"].get("actor_input_normalization", False),
    motion_anchor_ori_b=saved["config"].get("motion_anchor_ori_b", False),
  )
  result = actor.load_state_dict(saved["actor"], strict=False)
  return actor.to(device).eval(), saved


def make_policy(actor, mode: str):
  if mode == "dense":
    def dense_policy(history, reference):
      goal = actor.reference_features(reference, actor.default_q)
      return actor.forward_dense_features(history, goal)
    return dense_policy
  if mode == "cpose":
    return actor
  if mode == "masked_cpose":
    def masked_policy(history, reference):
      # Strict CPose-only deployment probe: remove the six exact
      # reference-anchor channels appended after the 97-dim proprio spec.
      if history.shape[-1] > 97:
        history = history.clone()
        history[..., 97:] = 0
      return actor(history, reference)
    return masked_policy
  if mode == "zero":
    def zero_cpose_policy(history, reference):
      cpose = actor.cpose_from_reference(reference)
      return actor.forward_features(history, torch.zeros_like(cpose))
    return zero_cpose_policy
  if mode == "shuffle":
    permutations = {}
    def shuffled_policy(history, reference):
      batch = len(history)
      if batch not in permutations:
        if batch > 1:
          generator = torch.Generator(device="cpu").manual_seed(1234 + batch)
          permutations[batch] = torch.randperm(batch, generator=generator).to(history.device)
        else:
          permutations[batch] = None
      permutation = permutations[batch]
      if permutation is None:
        cpose = torch.zeros_like(actor.cpose_from_reference(reference))
        return actor.forward_features(history, cpose)
      shuffled = {key: value[permutation] for key, value in reference.items()}
      return actor(history, shuffled)
    return shuffled_policy
  raise ValueError(f"Unknown eval mode {mode!r}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--manifest", type=Path, default=ROOT / "data/motions/boxing_20251226/manifest.json")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--modes", default="cpose,dense,shuffle,zero")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--max-envs", type=int, default=64)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--max-steps-per-clip", type=int)
  args = parser.parse_args()

  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches
  import src.tasks.supermimic.models.kinematics as sm_kinematics
  from src.tasks.supermimic.config.task_cfg import FoundationConfig
  from src.tasks.supermimic.env import SuperMimicEnv
  from src.tasks.supermimic.rl.evaluation import evaluate, evaluation_env_count
  from src.tasks.supermimic.models.kinematics import robot_metadata as base_robot_metadata, validate_robot_metadata

  apply_patches(proprio97=True, env="cb")
  sm_kinematics.robot_metadata = robot_metadata
  actor, saved = load_actor(args.checkpoint, args.device)
  modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
  if not modes:
    raise ValueError("At least one eval mode is required")

  # The evaluation pool is capped by clip count. One environment instance is
  # reused across modes; evaluate() always resets deterministic full-clip rows.
  num_envs = evaluation_env_count(args.manifest, (), args.max_envs)
  env = SuperMimicEnv(
    FoundationConfig(
      robot="g1_29dof",
      manifest=args.manifest,
      num_envs=num_envs,
      seed=args.seed,
      episode_length_s=1e9,
      relative_orientation=saved["config"].get("relative_orientation", False),
      motion_anchor_ori_b=saved["config"].get("motion_anchor_ori_b", False),
    ),
    device=args.device,
  )
  try:
    validate_robot_metadata(saved["robot_metadata"], base_robot_metadata(env.foundation_config.robot))
    print("[eval_cpose] using the current sm_port simulation for all compared modes; checkpoint physics metadata is not strict-matched", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mode in modes:
      policy = make_policy(actor, mode)
      report = evaluate(env, policy, args.max_steps_per_clip)
      report["mode"] = mode
      report["checkpoint"] = str(args.checkpoint)
      (args.output / f"evaluation_{mode}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
      summary[mode] = {
        "successes": report["successes"],
        "motion_count": len(report["motions"]),
        "mean_completion": sum(row["completion"] for row in report["motions"]) / len(report["motions"]),
        "normalized_return": report["normalized_return"],
        "failed": report["failed"],
      }
      print(
        f"[eval_cpose] {mode}: success {summary[mode]['successes']}/{summary[mode]['motion_count']} "
        f"completion {summary[mode]['mean_completion']:.3f} return {summary[mode]['normalized_return']:.3f}",
        flush=True,
      )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
  finally:
    env.close()


if __name__ == "__main__":
  main()

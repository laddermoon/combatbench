"""Playback/video export for CPose checkpoints using the vendored evaluator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR / "scripts"))


def main() -> None:
  import os

  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches

  env_variant = os.environ.get("SM_ENV", "cb")
  apply_patches(
    proprio97=os.environ.get("SM_PROPrio97", "1") != "0", env=env_variant
  )

  spec = importlib.util.spec_from_file_location(
    "evaluate_supermimic", VENDOR / "scripts" / "evaluate_supermimic.py"
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)

  from scripts.eval_cpose import load_actor as load_cpose_actor, make_policy

  def load_actor(checkpoint, manifest, device, clips=()):
    actor, saved = load_cpose_actor(Path(checkpoint), device)
    mode = os.environ.get("SM_CPOSE_EVAL_MODE", "cpose")
    return make_policy(actor, mode), saved, clips

  module.load_actor = load_actor
  # The warm-start was produced before the sm_port contact-memory override.
  # Keep playback comparable across modes rather than rejecting that metadata.
  module.validate_environment = lambda env, saved: None
  if env_variant == "cb":
    import src.tasks.supermimic.models.kinematics as sm_kinematics

    sm_kinematics.robot_metadata = robot_metadata
  module.main(playback=True)


if __name__ == "__main__":
  main()

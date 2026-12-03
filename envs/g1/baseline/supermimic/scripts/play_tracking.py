"""Play / export videos of a SuperMimic tracking policy on the CombatBench G1 env.

Thin launcher mirroring ``train_tracking.py``: applies the same sm_port
patches (CombatBench G1 simulation env + 97-dim proprioception + mjlab
asset-zoo robot metadata), then delegates to the vendored
``scripts/evaluate_supermimic.py`` in playback mode.

Headless video export (requires ffmpeg, MUJOCO_GL=egl):

    MUJOCO_GL=egl python scripts/play_tracking.py \
        --manifest data/motions/boxing_20251226/manifest.json \
        --clips kangning-015 --checkpoint /tmp/sm_f86_ws/policy_best.pt \
        --num-envs 1 --device cuda:0 --video out.mp4
"""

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
  if env_variant == "cb":
    from sm_port.metadata import robot_metadata

    # validate_environment resolves robot_metadata inside
    # src.tasks.supermimic.models.kinematics at call time, so the rebind
    # must land there (not on this module).
    import src.tasks.supermimic.models.kinematics as sm_kinematics

    sm_kinematics.robot_metadata = robot_metadata
  module.main(playback=True)


if __name__ == "__main__":
  main()

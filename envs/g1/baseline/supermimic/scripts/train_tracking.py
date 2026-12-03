"""Train SuperMimic (WM + BPTT motion tracking) on the CombatBench G1 env.

Thin launcher: applies the sm_port patches (CombatBench G1 simulation env +
97-dim proprioception + mjlab asset-zoo robot metadata), then delegates to
the vendored ``scripts/train_supermimic.py`` unchanged.

Usage (run under the SuperMimic venv, e.g. /tmp/supermimic_mjlab/.venv):

    python scripts/train_tracking.py \
        --manifest data/motions/boxing_20251226/manifest.json \
        --num-envs 256 --device cuda:0 --iterations 2000 \
        --output runs/tracking_r1
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))


def main() -> None:
  import os

  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches

  # SM_PROPrio97=0 keeps the upstream 93-dim observation (A/B isolation).
  # SM_ENV=upstream keeps the vendored robot/env (with its own FK metadata).
  env_variant = os.environ.get("SM_ENV", "cb")
  apply_patches(
    proprio97=os.environ.get("SM_PROPrio97", "1") != "0", env=env_variant
  )

  spec = importlib.util.spec_from_file_location(
    "train_supermimic", VENDOR / "scripts" / "train_supermimic.py"
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  # FK metadata must match the robot actually being simulated: the
  # asset-zoo G1 for the CombatBench env, the vendored RoboJuDo-Plus XML
  # for the upstream env.
  if env_variant == "cb":
    module.robot_metadata = robot_metadata
  module.main()


if __name__ == "__main__":
  main()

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
  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches

  apply_patches()

  spec = importlib.util.spec_from_file_location(
    "train_supermimic", VENDOR / "scripts" / "train_supermimic.py"
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  # FK metadata must come from the CombatBench robot (asset-zoo G1), not the
  # vendored RoboJuDo-Plus XML the upstream script would load.
  module.robot_metadata = robot_metadata
  module.main()


if __name__ == "__main__":
  main()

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

  # SM_INIT_FROM=<last.pt>: warm-start world/actor/critic (+optimizers) from a
  # checkpoint whose motion library differs (e.g. a converged subset run), so
  # the strict --resume clips/config equality check does not apply. Per-step LR
  # is rewritten by the schedule, so optimizer state is safe to carry over.
  init_from = os.environ.get("SM_INIT_FROM")
  if init_from:
    import torch

    from src.tasks.supermimic.rl.online_training import OnlineTrainer

    original_bootstrap = OnlineTrainer.bootstrap

    def bootstrap_then_init(self):
      original_bootstrap(self)
      saved = torch.load(init_from, map_location="cpu", weights_only=True)
      for name in (
        "world",
        "actor",
        "critic",
        "world_optimizer",
        "actor_optimizer",
        "critic_optimizer",
      ):
        getattr(self, name).load_state_dict(saved[name])
      print(
        f"[sm_port] warm-started world/actor/critic from {init_from} "
        f"(iter {saved.get('iteration')})"
      )

    OnlineTrainer.bootstrap = bootstrap_then_init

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

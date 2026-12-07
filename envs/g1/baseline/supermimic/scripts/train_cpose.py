"""Train a CPose-input interface on the warm-started SuperMimic G1 decoder.

Thin launcher in the same style as train_tracking.py. CPose-specific choices
are environment variables so the vendored CLI surface remains unchanged:

    SM_INIT_FROM=runs/full86_warmstart/last.pt  # dense warm-start (fresh runs)
    SM_CPOSE_DECODER_TRAINABLE=0|1              # c1 frozen / c2 unfrozen
    SM_CPOSE_WARMUP_UPDATES=500
    SM_CPOSE_ALIGNMENT_WEIGHT=0.1

Example:
    SM_ENV=cb SM_PROPrio97=1 SM_INIT_FROM=runs/full86_warmstart/last.pt \
    SM_CPOSE_DECODER_TRAINABLE=0 CUDA_VISIBLE_DEVICES=5 \
    python scripts/train_cpose.py \
      --manifest data/motions/boxing_20251226/manifest.json \
      --num-envs 1024 --device cuda:0 --iterations 2000 \
      --motion-anchor-ori-b --reference-dim 730 \
      --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
      --actor-input-normalization --critic-input-normalization \
      --world-model-normalization --world-prediction state_delta \
      --eval-interval 250 --output runs/cpose_c1 --no-compile
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))


def _flag(name: str, default: bool = False) -> bool:
  value = os.environ.get(name)
  if value is None:
    return default
  return value.lower() not in ("0", "false", "no", "off")


def main() -> None:
  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches

  env_variant = os.environ.get("SM_ENV", "cb")
  apply_patches(
    proprio97=os.environ.get("SM_PROPrio97", "1") != "0", env=env_variant
  )

  # SM_INIT_FROM is a fresh-run weight transplant. A real --resume of a CPose
  # checkpoint must not silently reload the dense ancestor over the CPose state.
  if "--resume" in sys.argv:
    os.environ.pop("SM_INIT_FROM", None)

  from sm_port.cpose_training import CPoseOnlineTrainer

  decoder_trainable = _flag("SM_CPOSE_DECODER_TRAINABLE", False)
  warmup_updates = int(os.environ.get("SM_CPOSE_WARMUP_UPDATES", "500"))
  warmup_batch_size = int(os.environ.get("SM_CPOSE_WARMUP_BATCH_SIZE", "1024"))
  alignment_weight = float(os.environ.get("SM_CPOSE_ALIGNMENT_WEIGHT", "0.1"))

  class ConfiguredCPoseTrainer(CPoseOnlineTrainer):
    def __init__(self, env, metadata, config, *, total_iterations=1000):
      super().__init__(
        env,
        metadata,
        config,
        total_iterations=total_iterations,
        decoder_trainable=decoder_trainable,
        warmup_updates=warmup_updates,
        warmup_batch_size=warmup_batch_size,
        alignment_weight=alignment_weight,
      )

  spec = importlib.util.spec_from_file_location(
    "train_supermimic", VENDOR / "scripts" / "train_supermimic.py"
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.OnlineTrainer = ConfiguredCPoseTrainer
  if env_variant == "cb":
    module.robot_metadata = robot_metadata
  module.main()


if __name__ == "__main__":
  main()

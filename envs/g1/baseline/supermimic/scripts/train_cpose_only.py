"""Train/continue a CPose tracker with CPose-only rewards."""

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
  if "--resume" in sys.argv:
    os.environ.pop("SM_INIT_FROM", None)

  # Dense reference full-state resets are allowed for the controlled boxing
  # pilot, but dense rewards must not affect data selection or termination.
  # Use uniform reset sampling and disable reference-relative failure resets.
  from src.tasks.supermimic.config.task_cfg import FoundationConfig

  original_training = FoundationConfig.training

  @classmethod
  def cpose_training_config(cls, **kwargs):
    kwargs.setdefault("sampling", "uniform")
    kwargs.setdefault("terminate_on_failure", True)
    return original_training(**kwargs)

  FoundationConfig.training = cpose_training_config

  # Collection uses reference-free physical fall termination. Dense tracking
  # reward may still be logged diagnostically by the env, but it does not drive
  # resets, sampling, actor rewards, critic targets, or termination labels.
  import src.tasks.supermimic.env as sm_env
  from sm_port.cpose_reward import cpose_failure_terms

  sm_env.failure_terms = cpose_failure_terms

  from sm_port.cpose_only_training import CPoseOnlyOnlineTrainer

  decoder_trainable = _flag("SM_CPOSE_DECODER_TRAINABLE", False)
  warmup_updates = int(os.environ.get("SM_CPOSE_WARMUP_UPDATES", "0"))
  warmup_batch_size = int(os.environ.get("SM_CPOSE_WARMUP_BATCH_SIZE", "1024"))
  alignment_weight = float(os.environ.get("SM_CPOSE_ALIGNMENT_WEIGHT", "0.0"))
  prior_weight = float(os.environ.get("SM_CPOSE_PRIOR_WEIGHT", "0.01"))
  critic_warmup_iterations = int(os.environ.get("SM_CPOSE_CRITIC_WARMUP_ITERS", "100"))

  class ConfiguredCPoseOnlyTrainer(CPoseOnlyOnlineTrainer):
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
        prior_weight=prior_weight,
        critic_warmup_iterations=critic_warmup_iterations,
      )

  spec = importlib.util.spec_from_file_location(
    "train_supermimic", VENDOR / "scripts" / "train_supermimic.py"
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.OnlineTrainer = ConfiguredCPoseOnlyTrainer
  if env_variant == "cb":
    module.robot_metadata = robot_metadata
  module.main()


if __name__ == "__main__":
  main()
